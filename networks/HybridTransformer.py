import torch
import torch.nn as nn
import torch.nn.functional as F
from .HybridTransformerPointnet2_utils import PointNetSetAbstraction, PointNetFeaturePropagation

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead=4, dropout=0.5):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

    def forward(self, x):
        attn_output, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_output)
        ff_output = self.ffn(x)
        x = self.norm2(x + ff_output)
        return x

class QueryPrototypeHead(nn.Module):
    """Прототипная (query-based) голова инстанс-сегментации.

    Даёт тот же интерфейс, которого ждёт код авторов
    (utils/instanceloss.py, Mask2Former-стиль):
        pred_logits : (B, Q, C+1) — логиты классов; последняя колонка = "объект не найден"
        pred_masks  : (B, Q, P)   — логиты масок по точкам
        pred_scores : (B, Q, 1)   — предсказание IoU маски (supervision по IoU)

    Как устроено:
      * каждый запрос q — обучаемый вектор query_emb[q];
      * логит маски точки p: <query_emb[q], W * f_p>, где f_p — признаки точек
        после FP1 (как в seg_head);
      * логит класса запроса — агрегация семантических вероятностей точек,
        взвешенных маской запроса (в лог-пространстве), плюс обучаемый
        логит "объект не найден" для каждого запроса.

    По умолчанию голова выключена: без неё state_dict модели не меняется и
    совместим со всеми ранее сохранёнными чекпоинтами.
    """

    def __init__(self, in_channels=128, num_queries=32, num_classes=53,
                 hidden=128, no_object_logit_init=2.0):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.proj = nn.Conv1d(in_channels, hidden, 1)
        self.query_emb = nn.Parameter(torch.randn(num_queries, hidden) * 0.02)
        self.no_object = nn.Parameter(
            torch.full((num_queries,), float(no_object_logit_init)))
        self.iou_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, feat, sem_probs):
        """
        Args:
            feat: (B, C_in, P) — признаки точек.
            sem_probs: (B, P, num_classes) — вероятности семантических классов.
        Returns:
            dict с 'pred_logits', 'pred_masks', 'pred_scores'.
        """
        b = feat.shape[0]
        f = self.proj(feat)                                     # (B, H, P)
        masks = torch.einsum('bhp,qh->bqp', f, self.query_emb)  # (B, Q, P) — логиты
        m = masks.sigmoid()                                    # (B, Q, P) — вероятности

        denom = m.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        agg = torch.einsum('bqp,bpc->bqc', m, sem_probs) / denom  # (B, Q, C)
        # Работаем в лог-пространстве: sigmoid(log p) = p, поэтому вероятности
        # из семантической головы остаются вероятностями, а не «логитами
        # в диапазоне [0,1]» (иначе BCE-with-logits никогда не был бы уверен).
        cls_logits = torch.log(agg.clamp(min=1e-6))
        no_object = self.no_object.view(1, -1, 1).expand(b, -1, 1)  # (B, Q, 1)
        logits = torch.cat([cls_logits, no_object], dim=-1)         # (B, Q, C+1)

        q = self.query_emb.unsqueeze(0).expand(b, -1, -1)            # (B, Q, H)
        scores = self.iou_head(q)                                   # (B, Q, 1)

        return {'pred_logits': logits, 'pred_masks': masks, 'pred_scores': scores}


class HybridPointTransformer(nn.Module):
    def __init__(self, num_classes=53, d_model=256, nhead=4, debug=False,
                 use_offset_head=False, use_query_head=False, num_queries=32):
        super().__init__()
        self.debug = debug
        # Необязательная offset-голова: предсказывает смещение каждой точки
        # к центроиду её инстанса (зуба). По этим смещениям точки потом
        # группируются в зубы (кластеризация -> постпроцессинг, подход
        # TeethGNN/IGIP из челленджа 3DTeethSeg'22).
        # По умолчанию выключена: тогда state_dict модели не меняется и
        # совместим со всеми ранее сохранёнными чекпоинтами.
        self.use_offset_head = use_offset_head

        self.sa1 = PointNetSetAbstraction(npoint=1024, radius=0.1, nsample=32, in_channel=3 + 6, mlp=[64, 64, 128],
                                          group_all=False, debug=self.debug)
        self.sa2 = PointNetSetAbstraction(npoint=256, radius=0.2, nsample=32, in_channel=128 + 3, mlp=[128, 128, 256],
                                          group_all=False, debug=self.debug)
        self.sa3 = PointNetSetAbstraction(npoint=64, radius=0.4, nsample=32, in_channel=256 + 3,
                                          mlp=[256, 256, d_model], group_all=False, debug=self.debug)

        self.transformer_blocks = nn.Sequential(
            TransformerBlock(d_model, nhead, dropout=0.5),
            TransformerBlock(d_model, nhead, dropout=0.5),
            TransformerBlock(d_model, nhead, dropout=0.5)
        )

        self.fp3 = PointNetFeaturePropagation(in_channel=d_model + 256, mlp=[256, 256])
        self.fp2 = PointNetFeaturePropagation(in_channel=256 + 128, mlp=[256, 128])
        self.fp1 = PointNetFeaturePropagation(in_channel=128 + 3, mlp=[128, 128, 128])

        self.seg_head = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv1d(128, num_classes, 1)
        )

        self.offset_head = None
        if use_offset_head:
            self.offset_head = nn.Sequential(
                nn.Conv1d(128, 128, 1, bias=False),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 3, 1)
            )

    def forward(self, pos, x):
        """Совместимый с прежним API проход: (logits) или (logits, offsets)."""
        logits, offsets, _ = self.forward_with_queries(pos, x)
        if offsets is not None:
            return logits, offsets
        return logits

    def forward_with_queries(self, pos, x):
        """Полный проход. Возвращает (logits, offsets, query_out).

        query_out = None, если query-голова выключена.
        """
        
        
        l0_xyz = pos.permute(0, 2, 1)
        l0_points = torch.cat([pos, x], dim=-1).permute(0, 2, 1)
        
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)

        transformer_in = l3_points.permute(0, 2, 1)
        
        transformer_out = self.transformer_blocks(transformer_in)
        
        l3_points = transformer_out.permute(0, 2, 1)

        
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        
        
        
        l0_points = self.fp1(l0_xyz, l1_xyz, l0_xyz, l1_points)
        
        
        logits = self.seg_head(l0_points)
        logits = logits.permute(0, 2, 1)

        offsets = None
        if self.offset_head is not None:
            # (B, 3, N) -> (B, N, 3)
            offsets = self.offset_head(l0_points).permute(0, 2, 1)

        query_out = None
        if self.query_head is not None:
            sem_probs = torch.softmax(logits, dim=-1)          # (B, P, C)
            query_out = self.query_head(l0_points, sem_probs)  # l0_points: (B, 128, P)

        return logits, offsets, query_out
