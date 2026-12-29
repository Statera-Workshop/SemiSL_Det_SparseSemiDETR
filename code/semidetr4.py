"""semidetr4.py - semi-supervised 2D detection with a DETR-type detector, first-pass check (S-train).

    python p4/semidetr4.py --model semi_detr      # semi_detr sparse_semi_detr
Data: data/p4_fus.npz (KITTI object images 128 x 416; vehicle, pedestrian, cyclist), a fixed 10 % of the train images labelled.
Detector (written here): ResNet-18 (ImageNet), stride 8 + 16 features, 2 encoder layers on stride 16, query selection from the encoder,
3 decoder layers with box refinement and sampled (deformable) cross-attention. Metric: mAP at IoU 0.5 over the three classes.
Reference: the same detector and steps on the labelled 10 % only. Pass: loss decreased and mAP above the reference. EMA teacher (0.999)
after a third of the steps. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "semi_detr": "Semi-DETR (Zhang et al. 2023): one-to-many matching on pseudo labels first and one-to-one later, consistency of queries "
                 "built from the teacher boxes in both views, pseudo boxes mined with a two-component score model per class",
    "sparse_semi_detr": "Sparse Semi-DETR (Shehzadi et al. 2024): queries refined with high-resolution features of the teacher boxes, and a filter "
                        "that keeps pseudo boxes by score and matching stability. Workshop: one-to-many stage as in Semi-DETR",
}
NC, D, Q = 3, 128, 100


def mlp(i, o, n=2):
    ly = []
    for _ in range(n - 1):
        ly += [nn.Linear(i, D), nn.ReLU()]
        i = D
    return nn.Sequential(*ly, nn.Linear(i, o))


def isig(x):
    return torch.logit(x.clamp(1e-4, 1 - 1e-4))


class Dec(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa, self.n = nn.MultiheadAttention(D, 8, batch_first=True), nn.ModuleList([nn.LayerNorm(D) for _ in range(3)])
        self.off, self.w, self.v = nn.Linear(D, 32), nn.Linear(D, 16), nn.Linear(D, D)
        self.ff, self.cls, self.box = mlp(D, D), nn.Linear(D, NC), mlp(D, 4, 3)
        nn.init.zeros_(self.off.weight)
        nn.init.uniform_(self.off.bias, -1, 1)
        nn.init.constant_(self.cls.bias, -4)
        nn.init.zeros_(self.box[-1].weight)
        nn.init.zeros_(self.box[-1].bias)

    def forward(self, q, pos, ref, fs, mask):
        h = self.n[0](q)
        q = q + self.sa(h + pos, h + pos, h, attn_mask=mask, need_weights=False)[0]
        h = self.n[1](q + pos)
        B, K = q.shape[:2]
        o = self.off(h).float().view(B, K, 2, 8, 2)
        g = (ref[:, :, None, None, :2] + o * ref[:, :, None, None, 2:] * 0.5) * 2 - 1
        s = [F.grid_sample(f.float(), g[:, :, i], align_corners=False).permute(0, 2, 3, 1) for i, f in enumerate(fs)]
        q = q + self.v((torch.cat(s, 2) * self.w(h).softmax(-1)[..., None]).sum(2).to(q.dtype))
        q = q + self.ff(self.n[2](q))
        return q, self.cls(q).float(), torch.sigmoid(isig(ref) + self.box(q).float())


class DETR(nn.Module):
    def __init__(self, pre=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pre else None)
        self.b1, self.b2 = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2), r.layer3
        self.p1, self.p2 = nn.Conv2d(128, D, 1), nn.Conv2d(256, D, 1)
        self.n1, self.n2 = nn.GroupNorm(8, D), nn.GroupNorm(8, D)
        self.pos = nn.Parameter(torch.randn(1, 208, D) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 512, 0.0, batch_first=True, norm_first=True), 2)
        self.mix = nn.Sequential(nn.Conv2d(D, D, 3, 1, 1), nn.GroupNorm(8, D), nn.ReLU())
        self.ec, self.eb = nn.Linear(D, NC), mlp(D, 4, 3)
        nn.init.constant_(self.ec.bias, -4)
        self.qe, self.rp, self.dec = nn.Embedding(Q, D), mlp(4, D), nn.ModuleList([Dec() for _ in range(3)])
        self.bq = mlp(D, D)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def feats(self, x):
        a = self.b1((x.float() / 255 - self.m) / self.s)
        b = self.n2(self.p2(self.b2(a)))
        h, w = b.shape[-2:]
        b = self.enc(b.flatten(2).transpose(1, 2) + self.pos).transpose(1, 2).reshape(-1, D, h, w)
        a = self.mix(self.n1(self.p1(a)) + F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False))
        return [a, b]

    def region(self, f, b):
        """3 x 3 features inside the boxes b [B K 4] (cx cy w h) of the stride 8 map -> mean [B K D]"""
        t = torch.linspace(-1 / 3, 1 / 3, 3, device=b.device)
        gy, gx = torch.meshgrid(t, t, indexing="ij")
        g = (b[:, :, None, :2] + torch.stack([gx, gy], -1).view(1, 1, 9, 2) * b[:, :, None, 2:]) * 2 - 1
        return F.grid_sample(f.float(), g, align_corners=False).mean(3).transpose(1, 2)

    def forward(self, x, extra=None):
        """extra = (query features, boxes) appended behind a mask; returns lists of (class logits, boxes) per stage, encoder first"""
        fs = self.feats(x)
        a = fs[0]
        B, _, h, w = a.shape
        t = a.flatten(2).transpose(1, 2)
        gy, gx = torch.meshgrid((torch.arange(h, device=x.device) + 0.5) / h, (torch.arange(w, device=x.device) + 0.5) / w, indexing="ij")
        an = torch.stack([gx, gy, torch.full_like(gx, 0.06), torch.full_like(gx, 0.2)], -1).view(1, -1, 4)
        ec, eb = self.ec(t).float(), torch.sigmoid(isig(an) + self.eb(t).float())
        i = ec.amax(-1).topk(Q, dim=1).indices
        ref = eb.gather(1, i[..., None].expand(-1, -1, 4)).detach()
        q, mask = self.qe.weight[None].expand(B, -1, -1).to(t.dtype), None
        if extra is not None:
            k = extra[0].shape[1]
            q, ref = torch.cat([q, extra[0].to(t.dtype)], 1), torch.cat([ref, extra[1]], 1)
            mask = torch.zeros(Q + k, Q + k, dtype=torch.bool, device=x.device)
            mask[:Q, Q:] = True
            mask[Q:, :Q] = True
        out, feat = [(ec, eb)], []
        for d in self.dec:
            q, c, b = d(q, self.rp(ref.to(t.dtype)), ref, fs, mask)
            out.append((c[:, :Q], b[:, :Q]))
            feat.append((q[:, Q:], c[:, Q:], b[:, Q:]))
            ref = b.detach()
        return out, feat, fs


def xyxy(b):
    return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)


def giou(a, b):
    """pairwise IoU and GIoU of [N 4], [M 4] xyxy"""
    lt, rb = torch.maximum(a[:, None, :2], b[None, :, :2]), torch.minimum(a[:, None, 2:], b[None, :, 2:])
    i = (rb - lt).clamp_min(0).prod(-1)
    sa, sb = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1), (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    u = (sa[:, None] + sb - i).clamp_min(1e-7)
    e = (torch.maximum(a[:, None, 2:], b[None, :, 2:]) - torch.minimum(a[:, None, :2], b[None, :, :2])).clamp_min(0).prod(-1).clamp_min(1e-7)
    return i / u, i / u - (e - u) / e


def losses(c, b, gt, many=False):
    """gt: list of (class [M], box cxcywh [M 4], weight [M]); many = one-to-many assignment (top candidates by score^0.5 * IoU^4)"""
    from scipy.optimize import linear_sum_assignment
    y, reg, n = torch.zeros_like(c), 0.0, 0.0
    p = torch.sigmoid(c)
    W = torch.ones_like(c)
    for i, (k, g, w) in enumerate(gt):
        if not len(k):
            continue
        with torch.no_grad():
            iou, gi = giou(xyxy(b[i]), xyxy(g))
            if many:
                s = p[i][:, k].clamp_min(1e-6) ** 0.5 * iou.clamp_min(1e-6) ** 2
                v, r = s.topk(min(9, len(s)), dim=0)
                best = torch.zeros_like(s).scatter_(0, r, v)
                keep = best.amax(1) > 1e-4
                r = torch.where(keep)[0]
                a = best[r].argmax(1)
            else:
                cost = 2 * -(p[i][:, k]) + 5 * torch.cdist(b[i], g, p=1) - 2 * gi
                r, a = (torch.from_numpy(t).to(c.device) for t in linear_sum_assignment(cost.float().cpu().numpy()))
        if not len(r):
            continue
        q = iou[r, a].clamp(0.05, 1) if many else torch.ones(len(r), device=c.device)
        y[i, r, k[a]] = q
        W[i, r] = w[a][:, None]
        g2 = torch.diagonal(giou(xyxy(b[i][r]), xyxy(g[a]))[1])
        reg = reg + ((5 * (b[i][r] - g[a]).abs().sum(1) + 2 * (1 - g2)) * w[a]).sum()
        n += float(w[a].sum())
    f = (p - y).abs() ** 2 * torch.where(y > 0, 0.25, 0.75) * F.binary_cross_entropy_with_logits(c, y, reduction="none") * W
    return (4 * f.sum() + reg) / max(1.0, n)


def total(out, gt, many=False):
    return sum(losses(c, b, gt, many) for c, b in out) / len(out)


def mean_ap(net, d, amp):
    net.eval()
    L, ng = [[] for _ in range(NC)], np.zeros(NC)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for i in range(0, len(d["img_val"]), 16):
            c, b = net(d["img_val"][i:i + 16])[0][-1]
            for j in range(len(c)):
                k, g = d["k_val"][i + j], d["g_val"][i + j]
                for q in range(NC):
                    gt = g[k == q]
                    ng[q] += len(gt)
                    s, o = torch.sigmoid(c[j, :, q]).sort(descending=True)
                    s, o = s[:50], o[:50]
                    iou = giou(xyxy(b[j][o]), xyxy(gt))[0].cpu().numpy() if len(gt) else np.zeros((len(o), 0))
                    used = np.zeros(len(gt), bool)
                    for v, r in zip(s.cpu().numpy(), iou):
                        r = np.where(used, 0, r)
                        tp = bool(len(r) and r.max() >= 0.5)
                        if tp:
                            used[r.argmax()] = True
                        L[q].append((v, tp))
    net.train()
    ap = []
    for q in range(NC):
        if not ng[q]:
            continue
        t = np.array([v for _, v in sorted(L[q], key=lambda u: -u[0])], float)
        rc, pr = np.cumsum(t) / ng[q], np.cumsum(t) / np.arange(1, len(t) + 1)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        ap.append(float(np.sum(np.diff(np.r_[0, rc]) * pr)))
    return float(np.mean(ap)), [round(v, 3) for v in ap]


def view(x, gt, strong):
    """horizontal flip, brightness / contrast; strong adds noise and grey patches"""
    x = x.float()
    n = len(x)
    f = torch.rand(n, device=x.device) < 0.5
    x = torch.where(f[:, None, None, None], x.flip(-1), x)
    out = [(k, torch.cat([1 - b[:, :1], b[:, 1:]], 1) if f[i] else b, w) for i, (k, b, w) in enumerate(gt)]
    r = 0.4 if strong else 0.2
    a = 1 + r * (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * (1 + r * (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1)) + m * a
    if strong:
        x = x + 12 * torch.randn_like(x)
        k = (torch.rand(n, 1, 8, 26, device=x.device) < 0.08).float()
        k = F.interpolate(k, size=x.shape[-2:], mode="nearest")
        x = x * (1 - k) + 114 * k
    return x.clamp(0, 255), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true")
    a = ap.parse_args()
    run, m = make_run(f"sdet4_{a.model}", "P4_SEMI2D", "S-train", a.max_min), a.model

    def go():
        s = seed()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z, d = dev.type == "cuda", np.load(DATA / "p4_fus.npz"), {}
        for sp in ("train", "val"):
            d[f"img_{sp}"] = torch.from_numpy(z[f"img_{sp}"]).to(dev)
            b, q = torch.from_numpy(z[f"b_{sp}"][..., 0]).to(dev), torch.from_numpy((z[f"b2_{sp}"].clip(-1, 1) + 1) / 2).to(dev)
            q = torch.cat([(q[..., :2] + q[..., 2:]) / 2, q[..., 2:] - q[..., :2]], -1)
            ok = (b >= 0) & (q[..., 2:].amin(-1) > 0.005)
            d[f"k_{sp}"], d[f"g_{sp}"] = [k[o].long() for k, o in zip(b, ok)], [g[o] for g, o in zip(q, ok)]
        n = len(d["img_train"])
        lab = np.random.default_rng(777).choice(n, max(2, n // 10), replace=False)
        unl = np.setdiff1d(np.arange(n), lab)

        def fit(semi, key):
            torch.manual_seed(s)
            rng, net, tea = np.random.default_rng(s), DETR(not a.no_pre).to(dev), None
            enc = {id(p) for p in list(net.b1.parameters()) + list(net.b2.parameters())}
            opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in enc]},
                                     {"params": [p for p in net.parameters() if id(p) in enc]}], 2e-4, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 4e-5], total_steps=a.steps + 1, pct_start=0.05)
            burn, bank, cnt, lu = a.steps // 3, [[] for _ in range(NC)], 0, 0.0
            thr = [0.4] * NC
            for step in range(a.steps):
                i = rng.choice(lab, a.bs)
                x, gt = view(d["img_train"][torch.from_numpy(i).to(dev)], [(d["k_train"][j], d["g_train"][j], torch.ones(len(d["k_train"][j]), device=dev)) for j in i], False)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    ls = total(net(x)[0], gt)
                    loss = ls
                    if semi and step >= burn:
                        if tea is None:
                            tea = copy.deepcopy(net).eval().requires_grad_(False)
                        xu = d["img_train"][torch.from_numpy(rng.choice(unl, a.bs)).to(dev)].float()
                        with torch.no_grad():
                            to, _, tf = tea(xu)
                            sc, k = torch.sigmoid(to[-1][0]).max(-1)
                            pg = []
                            for j in range(a.bs):
                                t = torch.tensor(thr, device=dev)[k[j]]
                                keep = sc[j] > t
                                if m == "sparse_semi_detr":                                              # stable boxes: the last two layers agree
                                    st = torch.diagonal(giou(xyxy(to[-1][1][j]), xyxy(to[-2][1][j]))[0]) > 0.6
                                    keep = (sc[j] > t * 0.8) & st
                                r = torch.where(keep)[0][:40]
                                pg.append((k[j][r], to[-1][1][j][r], sc[j][r]))
                                cnt += len(r)
                                for q in range(NC):
                                    bank[q] = (bank[q] + sc[j][(k[j] == q) & (sc[j] > 0.05)].tolist())[-2000:]
                            tb = to[-1][1].gather(1, sc.topk(20, dim=1).indices[..., None].expand(-1, -1, 4))      # boxes for the shared queries
                            tq = tea.region(tf[0], tb)
                        if step % 200 == 0:
                            thr = [gmm(b) for b in bank]
                        fl = torch.arange(a.bs, device=dev)
                        xs, pg2 = view(xu, [(p[0], torch.cat([p[1], tb[j]]), p[2]) for j, p in enumerate(pg)], True)
                        tb2 = torch.stack([p[1][-20:] for p in pg2])
                        pg2 = [(k_, b_[:len(k_)], w_) for k_, b_, w_ in pg2]
                        many = step < burn + (a.steps - burn) * 0.6
                        if m == "semi_detr":
                            o, ex, sf = net(xs, (net.bq(tq.to(torch.float32)), tb2))
                            with torch.no_grad():                                                        # the student region features give the teacher queries
                                _, et, _ = tea(xu, (tea.bq(tea.region(sf[0].detach(), tb2)), tb))
                            cq = sum((1 - F.cosine_similarity(u[0].float(), v[0].float(), dim=-1)).mean() for u, v in zip(ex, et)) / 3
                        else:
                            o, ex, _ = net(xs, (net.bq(tq.to(torch.float32)), tb2))
                            tc = torch.sigmoid(to[-1][0]).gather(1, sc.topk(20, dim=1).indices[..., None].expand(-1, -1, NC))
                            cq = sum(F.binary_cross_entropy_with_logits(u[1], tc) + (u[2] - tb2).abs().mean() for u in ex) / 3
                        lu_ = total(o, pg2, many)
                        loss = ls + min(1.0, (step - burn) / 500) * (lu_ + cq)
                        lu = lu_.item()
                        del fl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()
                if tea is not None:
                    with torch.no_grad():
                        for t, q in zip(tea.state_dict().values(), net.state_dict().values()):
                            t.mul_(0.999).add_(q, alpha=0.001) if t.is_floating_point() else t.copy_(q)
                if step % 25 == 0:
                    run.log(step, **{key: ls.item(), key + "_unsup": lu})
                if run.out_of_time():
                    break
            return mean_ap(net, d, amp), step + 1, cnt, [round(t, 2) for t in thr]
        (ref, rc), _, _, _ = fit(False, "loss_ref")
        if run.out_of_time():
            return finish(run, "blocked", "time cap reached in the reference", notes=NOTES[m])
        (val, vc), ns, cnt, th = fit(True, "loss")
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the 10 % supervised reference" if ok else
                      ("no loss decrease" if not conv else "not above the 10 % supervised reference"), "val mAP at IoU 0.5 (3 classes)", round(val, 4),
                      round(ref, 4), f"{NOTES[m]}; class AP {vc}, reference {rc}; {len(lab)} labelled / {len(unl)} unlabelled images, {ns} steps, {cnt} pseudo "
                      f"boxes, last thresholds {th}{gpu_note()}")
    guarded(run, NOTES[m], go)


def gmm(v):
    """score where the upper of two Gaussian components becomes more likely"""
    if len(v) < 50:
        return 0.4
    x = np.array(v)
    m, s, w = np.array([np.quantile(x, 0.2), np.quantile(x, 0.95)]), np.array([0.1, 0.1]), np.array([0.7, 0.3])
    for _ in range(30):
        p = w * np.exp(-0.5 * ((x[:, None] - m) / s) ** 2) / s + 1e-12
        p /= p.sum(1, keepdims=True)
        n = p.sum(0)
        m, w = (p * x[:, None]).sum(0) / n, n / len(x)
        s = np.sqrt((p * (x[:, None] - m) ** 2).sum(0) / n).clip(0.02)
    g = np.linspace(0.05, 0.95, 91)
    p = w * np.exp(-0.5 * ((g[:, None] - m) / s) ** 2) / s
    k = np.where(p[:, 1] > p[:, 0])[0]
    return float(np.clip(g[k[0]] if len(k) else 0.4, 0.2, 0.7))


if __name__ == "__main__":
    main()
