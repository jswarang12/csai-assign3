# ── Install dependencies (run once on Kaggle / Colab) ──────────────────────────
import subprocess, sys
packages = [
    'torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118',
    'timm',
    'scikit-learn',
    'scipy',
    'matplotlib',
    'seaborn',
    'pandas',
    'numpy',
    'Pillow',
    'tqdm',
    'gdown',
]
for pkg in packages:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet'] + pkg.split(), check=True)
print('All packages installed.')

import re
import numpy as np
from pathlib import Path

SUBJ = 'subj04'

# Hardcoded paths matching the exact Kaggle dataset structure
DRIVE_ROOT    = Path('/content/drive/MyDrive/Colab_data/algonauts_2023_tutorial_data')

TRAIN_SUBJ_DIR = DRIVE_ROOT / SUBJ / 'training_split'
TRAIN_IMG_DIR  = TRAIN_SUBJ_DIR  / 'training_images'
TRAIN_FMRI_DIR = TRAIN_SUBJ_DIR  / 'training_fmri'
ROI_DIR        = DRIVE_ROOT / SUBJ /'roi_masks'

TEST_SUBJ_DIR  = DRIVE_ROOT / SUBJ / 'test_split'
TEST_IMG_DIR   = TEST_SUBJ_DIR / 'test_images'
TEST_FMRI_DIR  = Path('/content/drive/MyDrive/Colab_data/upload/test_fmri')
TEST_CEIL_DIR  = Path('/content/drive/MyDrive/Colab_data/upload/noise_ceiling')

# ── Load training fMRI ────────────────────────────────────────────────────────
lh_fmri_train = np.load(TRAIN_FMRI_DIR / 'lh_training_fmri.npy')
rh_fmri_train = np.load(TRAIN_FMRI_DIR / 'rh_training_fmri.npy')

# ── Load test fMRI ────────────────────────────────────────────────────────────
lh_fmri_test = np.load(TEST_FMRI_DIR / 'lh_test_fmri.npy')
rh_fmri_test = np.load(TEST_FMRI_DIR / 'rh_test_fmri.npy')

# ── Load noise ceiling (optional) ─────────────────────────────────────────────
# Noise ceiling files are expected alongside test fMRI in the same split folder.
# Place lh_noise_ceiling.npy / rh_noise_ceiling.npy inside test_split/test_fmri/
# if available; otherwise they are skipped gracefully.
lh_nc_path = TEST_CEIL_DIR / 'lh_noise_ceiling.npy'
rh_nc_path = TEST_CEIL_DIR / 'rh_noise_ceiling.npy'
lh_nc = np.load(lh_nc_path) if lh_nc_path.exists() else None
rh_nc = np.load(rh_nc_path) if rh_nc_path.exists() else None

# ── Collect image paths (index-sorted, matching ref notebook convention) ───────
def sorted_img_paths(folder):
    paths = list(Path(folder).glob('*.png')) + list(Path(folder).glob('*.jpg'))
    return sorted(paths, key=lambda p: int(re.search(r'(\d+)', p.stem).group(1)))

train_image_paths = sorted_img_paths(TRAIN_IMG_DIR)
test_image_paths  = sorted_img_paths(TEST_IMG_DIR)

# ── Summary ───────────────────────────────────────────────────────────────────
print(f'Subject          : {SUBJ}')
print(f'Train images     : {len(train_image_paths)}')
print(f'Test  images     : {len(test_image_paths)}')
print(f'LH train fMRI    : {lh_fmri_train.shape}')
print(f'RH train fMRI    : {rh_fmri_train.shape}')
print(f'LH test  fMRI    : {lh_fmri_test.shape}')
print(f'RH test  fMRI    : {rh_fmri_test.shape}')
if lh_nc is not None:
    print(f'LH noise ceiling : {lh_nc.shape}')
if rh_nc is not None:
    print(f'RH noise ceiling : {rh_nc.shape}')# ── 3.2.3  Text / semantic embeddings via CLIP and SigLIP text encoders ────────


def clip_text_feats(paths, split, prompt_type, bs=128):
    texts = [
        captions[split].get(p.name, {}).get(prompt_type, "a photograph")
        for p in paths
    ]
    out = []
    for i in tqdm(range(0, len(texts), bs),
                  desc=f"CLIP text [{prompt_type[:6]}]", leave=False):
        batch  = texts[i:i+bs]
        inputs = clip_proc(
            text=batch, return_tensors="pt",
            padding=True, truncation=True, max_length=77
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            f = clip_model.get_text_features(**inputs)
        out.append(f.cpu().float().numpy())
    return l2norm(np.vstack(out))
 
def siglip_text_feats(paths, split, prompt_type, bs=64):
    texts = [
        captions[split].get(p.name, {}).get(prompt_type, "a photograph")
        for p in paths
    ]
    out = []
    for i in tqdm(range(0, len(texts), bs),
                  desc=f"SigLIP text [{prompt_type[:6]}]", leave=False):
        batch  = texts[i:i+bs]
        inputs = siglip_proc(
            text=batch, return_tensors="pt",
            padding=True, truncation=True, max_length=64
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()
                  if isinstance(v, torch.Tensor)}
        with torch.no_grad():
            f = siglip_model.get_text_features(**inputs)
        out.append(f.cpu().float().numpy())
    return l2norm(np.vstack(out))
 
print("Encoding captions …")
clip_sem_obj_tr = clip_text_feats(train_paths, "train", "object_centric")
clip_sem_obj_te = clip_text_feats(test_paths,  "test",  "object_centric")
clip_sem_scn_tr = clip_text_feats(train_paths, "train", "scene_centric")
clip_sem_scn_te = clip_text_feats(test_paths,  "test",  "scene_centric")
 
siglip_sem_obj_tr = siglip_text_feats(train_paths, "train", "object_centric")
siglip_sem_obj_te = siglip_text_feats(test_paths,  "test",  "object_centric")
 
# Primary semantic embedding = object-centric
clip_sem_tr   = clip_sem_obj_tr;   clip_sem_te   = clip_sem_obj_te
siglip_sem_tr = siglip_sem_obj_tr; siglip_sem_te = siglip_sem_obj_te
 
print(f"  CLIP semantic:   train={clip_sem_tr.shape}  test={clip_sem_te.shape}")
print(f"  SigLIP semantic: train={siglip_sem_tr.shape}  test={siglip_sem_te.shape}")
 
# %%
# ── 3.2.4  Joint visual + semantic embeddings (block-wise, re-normalised) ──────
clip_jnt_tr   = l2norm(np.hstack([clip_vis_tr,   clip_sem_tr]))    # (N, 1024)
clip_jnt_te   = l2norm(np.hstack([clip_vis_te,   clip_sem_te]))
siglip_jnt_tr = l2norm(np.hstack([siglip_vis_tr, siglip_sem_tr]))  # (N, 1536)
siglip_jnt_te = l2norm(np.hstack([siglip_vis_te, siglip_sem_te]))
 
# %%
# ── 3.2.5  Decode brain → each target space ──────────────────────────────────
vlm_targets = {
    'CLIP Visual':     (clip_vis_tr,   clip_vis_te),
    'CLIP Semantic':   (clip_sem_tr,   clip_sem_te),
    'CLIP Joint':      (clip_jnt_tr,   clip_jnt_te),
    'SigLIP Visual':   (siglip_vis_tr, siglip_vis_te),
    'SigLIP Semantic': (siglip_sem_tr, siglip_sem_te),
    'SigLIP Joint':    (siglip_jnt_tr, siglip_jnt_te),
}
 
vlm_results = {}
for name, (Ytr, Yte) in vlm_targets.items():
    bank = l2norm(np.vstack([Ytr, Yte]))
    pred = l2norm(ridge_predict(X_tr_wb_z, Ytr, X_te_wb_z))
    m    = retrieval_metrics(pred, bank, N_TRAIN, N_TEST)
    cs   = float(np.mean(np.sum(pred * l2norm(Yte), axis=1)))
    vlm_results[name] = dict(m=m, cos_sim=cs, pred=pred, Ytr=Ytr, Yte=Yte)
    print(f"  {name:<20}: Top-1={m['top1']:.3f}  Top-5={m['top5']:.3f}  "
          f"MedRnk={m['median_rank']:.0f}  MRR={m['mrr']:.3f}  Cos={cs:.3f}")
 
# %%
# ── 3.2.6  Prompt ablation: object-centric vs scene-centric ──────────────────
print("\nPrompt Ablation (CLIP text decoder, Whole Brain):")
for pname, Ytr, Yte in [
    ("object_centric", clip_sem_obj_tr, clip_sem_obj_te),
    ("scene_centric",  clip_sem_scn_tr, clip_sem_scn_te),
]:
    bank = l2norm(np.vstack([Ytr, Yte]))
    pred = l2norm(ridge_predict(X_tr_wb_z, Ytr, X_te_wb_z))
    m    = retrieval_metrics(pred, bank, N_TRAIN, N_TEST)
    cs   = float(np.mean(np.sum(pred * l2norm(Yte), axis=1)))
    print(f"  {pname:<20}: Top-1={m['top1']:.3f}  Top-5={m['top5']:.3f}  "
          f"MedRnk={m['median_rank']:.0f}  Cos={cs:.3f}")
 
# %%
# ── 3.2.7  Joint re-ranking: Reciprocal Rank Fusion (visual + semantic) ───────
def rrf_retrieval(pred_vis, pred_sem, bank_vis, bank_sem,
                  n_train, n_test, k=60):
    """Reciprocal Rank Fusion of visual and semantic similarity rankings."""
    sim_v = l2norm(pred_vis) @ l2norm(bank_vis).T   # (N_test, N_bank)
    sim_s = l2norm(pred_sem) @ l2norm(bank_sem).T
    N     = sim_v.shape[1]
    top1, top5, ranks = 0, 0, []
    for i in range(n_test):
        gt    = n_train + i
        rv    = np.argsort(-sim_v[i])
        rs    = np.argsort(-sim_s[i])
        score = np.zeros(N)
        for rank, idx in enumerate(rv): score[idx] += 1.0 / (k + rank + 1)
        for rank, idx in enumerate(rs): score[idx] += 1.0 / (k + rank + 1)
        rk = int(np.where(np.argsort(-score) == gt)[0][0]) + 1
        ranks.append(rk)
        top1 += rk == 1
        top5 += rk <= 5
    return dict(
        top1=top1 / n_test,
        top5=top5 / n_test,
        median_rank=float(np.median(ranks)),
        mrr=float(np.mean([1 / r for r in ranks]))
    )
 
pred_cv = vlm_results['CLIP Visual']['pred']
pred_cs = vlm_results['CLIP Semantic']['pred']
bank_cv = np.vstack([clip_vis_tr, clip_vis_te])
bank_cs = np.vstack([clip_sem_tr, clip_sem_te])
rrf_m   = rrf_retrieval(pred_cv, pred_cs, bank_cv, bank_cs, N_TRAIN, N_TEST)
print(f"\nRRF (CLIP vis+sem): Top-1={rrf_m['top1']:.3f}  "
      f"Top-5={rrf_m['top5']:.3f}  MedRnk={rrf_m['median_rank']:.0f}  "
      f"MRR={rrf_m['mrr']:.3f}")
 
# %%
# ── 3.2.8  Caption-level semantic similarity (sentence-transformers) ──────────
try:
    from sentence_transformers import SentenceTransformer
    sent_enc = SentenceTransformer('all-MiniLM-L6-v2')
 
    def cap_sim_score(test_paths_list, retrieved_idxs,
                      all_paths_list, n_train):
        sims = []
        for qi, ret_top5 in enumerate(retrieved_idxs):
            qcap = (captions['test']
                    .get(test_paths_list[qi].name, {})
                    .get('object_centric', ''))
            rcaps = []
            for idx in ret_top5:
                split = 'train' if idx < n_train else 'test'
                rcaps.append(
                    captions[split]
                    .get(all_paths_list[idx].name, {})
                    .get('object_centric', '')
                )
            qe  = sent_enc.encode([qcap], normalize_embeddings=True)
            re_ = sent_enc.encode(rcaps,  normalize_embeddings=True)
            sims.append(float(np.mean(re_ @ qe.T)))
        return float(np.mean(sims))
 
    bank_cv_norm    = l2norm(bank_cv)
    sim_cv          = l2norm(pred_cv) @ bank_cv_norm.T
    top5_per_sample = [np.argsort(-sim_cv[i])[:5].tolist()
                       for i in range(N_TEST)]
    css_clip = cap_sim_score(test_paths, top5_per_sample, all_paths, N_TRAIN)
    print(f"\nCaption-level semantic similarity (CLIP visual, top-5): "
          f"{css_clip:.3f}")
except ImportError:
    print("sentence-transformers not installed; skipping caption similarity.")
    css_clip = None
 
# %%
# ── 3.2.9  Section 3.2 Summary Table ─────────────────────────────────────────
print("\n" + "=" * 78)
print(f"{'Model':<25}  {'Top-1':>7}  {'Top-5':>7}  "
      f"{'MedRnk':>8}  {'MRR':>7}  {'Cos':>7}")
print("-" * 78)
mm = cnn_results[best_cnn]['m_wb']
print(f"{'CNN Best (' + best_cnn + ')':<25}  {mm['top1']:>7.3f}  "
      f"{mm['top5']:>7.3f}  {mm['median_rank']:>8.1f}  "
      f"{mm['mrr']:>7.3f}  {cnn_results[best_cnn]['cos_sim']:>7.3f}")
for name, r in vlm_results.items():
    m = r['m']
    print(f"{name:<25}  {m['top1']:>7.3f}  {m['top5']:>7.3f}  "
          f"{m['median_rank']:>8.1f}  {m['mrr']:>7.3f}  {r['cos_sim']:>7.3f}")
print(f"{'CLIP RRF (joint)':<25}  {rrf_m['top1']:>7.3f}  "
      f"{rrf_m['top5']:>7.3f}  {rrf_m['median_rank']:>8.1f}  "
      f"{rrf_m['mrr']:>7.3f}  {'—':>7}")
print("=" * 78)
 
# %%
# ── 3.2.10  Qualitative panel for CLIP Joint decoder ─────────────────────────
qualitative_panel(
    vlm_results['CLIP Joint']['pred'],
    vlm_results['CLIP Joint']['Ytr'],
    vlm_results['CLIP Joint']['Yte'],
    test_paths, train_paths,
    captions_dict=captions,
    title="Section 3.2 — Top-5 Retrieval | CLIP Joint (Visual+Semantic)",
    save_path=OUT_DIR / "sec32_top5_retrieval_clip_joint.png"
)
 
# %% [markdown]
# ## Section 3.3 — Hierarchical and ROI-wise Brain Decoding with Transformers
#
# Transformer backbone : CLIP ViT-B/32 vision tower (12 transformer blocks)
# Probed depths (layers): 2 (early), 5 (mid), 8 (late), 11 (final)
# Pooling rule          : CLS token (position 0) extracted at each depth
 
# %%
# ── 3.3.1  Extract CLIP ViT-B/32 intermediate layer representations ───────────
LAYER_IDX   = [2, 5, 8, 11]
LAYER_NAMES = ['early', 'mid', 'late', 'final']
 
class CLIPLayerHook:
    """Capture CLS-token output at each specified CLIP encoder block."""
    def __init__(self, vision_model, layer_indices):
        self.feats  = {}
        self._hooks = []
        for idx in layer_indices:
            h = vision_model.encoder.layers[idx].register_forward_hook(
                self._make_hook(idx)
            )
            self._hooks.append(h)
 
    def _make_hook(self, idx):
        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out  # (B, seq, D)
            self.feats[idx] = h[:, 0, :].detach().cpu().float()  # CLS token
        return fn
 
    def remove(self):
        [h.remove() for h in self._hooks]
 
clip_vision = clip_model.vision_model
hook_obj    = CLIPLayerHook(clip_vision, LAYER_IDX)
 
def extract_clip_layers(paths, bs=64):
    layer_lists = {idx: [] for idx in LAYER_IDX}
    for i in tqdm(range(0, len(paths), bs), desc="CLIP layers", leave=False):
        imgs   = [Image.open(p).convert('RGB') for p in paths[i:i+bs]]
        inputs = clip_proc(images=imgs, return_tensors="pt")
        pv     = inputs['pixel_values'].to(DEVICE)
        hook_obj.feats = {}
        with torch.no_grad():
            clip_vision(pixel_values=pv)
        for idx in LAYER_IDX:
            layer_lists[idx].append(hook_obj.feats[idx].numpy())
    return {idx: l2norm(np.vstack(v)) for idx, v in layer_lists.items()}
 
print("Extracting CLIP intermediate layers for train images …")
train_layers = extract_clip_layers(train_paths)
print("Extracting CLIP intermediate layers for test images …")
test_layers  = extract_clip_layers(test_paths)
hook_obj.remove()
 
for idx, nm in zip(LAYER_IDX, LAYER_NAMES):
    print(f"  Layer {idx:2d} ({nm}): train={train_layers[idx].shape}")
 
# %%
# ── 3.3.2  ROI-wise ridge decoders for each layer × ROI combination ───────────
hier_roi_sets = {
    'Whole Brain':        (X_tr_wb_z,      X_te_wb_z),
    'prf-visualrois (A)': (X_tr_prf_z,     X_te_prf_z),
    'floc-faces (C)':     (X_tr_faces_z,   X_te_faces_z),
    'streams':            (X_tr_streams_z, X_te_streams_z),
}
 
hier_results = {roi: {} for roi in hier_roi_sets}
 
for roi_name, (Xtr, Xte) in hier_roi_sets.items():
    print(f"\n── ROI: {roi_name} ({Xtr.shape[1]} verts) ──")
    for lidx, lname in zip(LAYER_IDX, LAYER_NAMES):
        Ytr  = train_layers[lidx]
        Yte  = test_layers[lidx]
        bank = l2norm(np.vstack([Ytr, Yte]))
        pred = l2norm(ridge_predict(Xtr, Ytr, Xte))
        m    = retrieval_metrics(pred, bank, N_TRAIN, N_TEST)
        cs   = float(np.mean(np.sum(pred * l2norm(Yte), axis=1)))
        pr   = float(np.mean([
            pearsonr(pred[:, j], Yte[:, j])[0]
            for j in np.random.choice(pred.shape[1], 64, replace=False)
        ]))
        hier_results[roi_name][lname] = dict(
            top1=m['top1'], top5=m['top5'],
            median_rank=m['median_rank'], mrr=m['mrr'],
            cos_sim=cs, pearson=pr, pred=pred, Yte=Yte
        )
        print(f"  {lname:6s} (L{lidx:2d}): Top-1={m['top1']:.3f}  "
              f"Top-5={m['top5']:.3f}  MedRnk={m['median_rank']:.0f}  "
              f"Cos={cs:.3f}  Pearson={pr:.3f}")
 
# %%
# ── 3.3.3  RSA — Representational Similarity Analysis ────────────────────────
def rsa_score(pred, true, n_samples=150):
    if len(pred) > n_samples:
        idx  = np.random.choice(len(pred), n_samples, replace=False)
        pred = pred[idx]; true = true[idx]
    rdm_p = 1 - l2norm(pred) @ l2norm(pred).T
    rdm_t = 1 - l2norm(true) @ l2norm(true).T
    tri   = np.triu_indices(len(pred), k=1)
    r, _  = spearmanr(rdm_p[tri], rdm_t[tri])
    return float(r)
 
# ── 3.3.4  Linear CKA ────────────────────────────────────────────────────────
def linear_cka(X, Y):
    n = X.shape[0]
    def centre(K):
        H = np.eye(n) - 1 / n
        return H @ K @ H
    Kx  = centre(X @ X.T)
    Ky  = centre(Y @ Y.T)
    num = np.trace(Kx @ Ky) / (n - 1) ** 2
    den = np.sqrt(
        np.trace(Kx @ Kx) / (n - 1) ** 2 *
        np.trace(Ky @ Ky) / (n - 1) ** 2
    )
    return float(num / den) if den > 1e-12 else 0.0
 
align_results = {roi: {} for roi in hier_roi_sets}
N_ALN = min(150, N_TEST)
 
print("\nRSA & CKA:")
for roi_name in hier_roi_sets:
    for lname in LAYER_NAMES:
        r    = hier_results[roi_name][lname]
        pred = r['pred'][:N_ALN]
        Yte  = r['Yte'][:N_ALN]
        rsa  = rsa_score(pred, Yte)
        cka  = linear_cka(pred, Yte)
        align_results[roi_name][lname] = dict(rsa=rsa, cka=cka)
    print(
        f"  {roi_name:<25}: " +
        "  ".join(
            f"{ln}(RSA={align_results[roi_name][ln]['rsa']:.3f},"
            f"CKA={align_results[roi_name][ln]['cka']:.3f})"
            for ln in LAYER_NAMES
        )
    )
 
# %%
# ── 3.3.5  Hierarchical performance plots ────────────────────────────────────
colors  = {
    'Whole Brain':        '#1f77b4',
    'prf-visualrois (A)': '#ff7f0e',
    'floc-faces (C)':     '#2ca02c',
    'streams':            '#d62728',
}
markers = {
    'Whole Brain':        'o',
    'prf-visualrois (A)': 's',
    'floc-faces (C)':     '^',
    'streams':            'D',
}
 
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
axes = axes.flatten()
 
metrics_plot = [
    ('top1',    'Top-1 Retrieval Accuracy'),
    ('top5',    'Top-5 Retrieval Accuracy'),
    ('mrr',     'Mean Reciprocal Rank'),
    ('cos_sim', 'Cosine Similarity (pred vs true)'),
    ('pearson', 'Pearson Correlation (per-dim avg)'),
]
 
for ax, (key, title) in zip(axes[:5], metrics_plot):
    for roi_name in hier_roi_sets:
        vals = [hier_results[roi_name][ln][key] for ln in LAYER_NAMES]
        ax.plot(
            LAYER_NAMES, vals,
            f'-{markers[roi_name]}',
            color=colors[roi_name],
            label=roi_name, lw=2, ms=8
        )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Layer Depth')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
 
# RSA heatmap
ax = axes[5]
rsa_data = np.array([
    [align_results[r][ln]['rsa'] for ln in LAYER_NAMES]
    for r in hier_roi_sets
])
im = ax.imshow(rsa_data, aspect='auto', cmap='RdYlGn',
               vmin=0, vmax=rsa_data.max() + 0.05)
ax.set_xticks(range(4)); ax.set_xticklabels(LAYER_NAMES)
ax.set_yticks(range(4)); ax.set_yticklabels(list(hier_roi_sets))
ax.set_title('RSA Score (Spearman) — ROI × Layer', fontsize=11)
plt.colorbar(im, ax=ax, shrink=0.8)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{rsa_data[i, j]:.3f}',
                ha='center', va='center', fontsize=8)
 
plt.suptitle('Section 3.3 — Hierarchical Decoding Performance',
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / "sec33_hierarchical_performance.png",
            bbox_inches='tight', dpi=100)
plt.show()
plt.close()
 
# %%
# ── 3.3.6  RSA + CKA side-by-side heatmaps ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, (key, title) in zip(
    axes,
    [('rsa', 'RSA (Spearman)'), ('cka', 'Linear CKA')]
):
    data = np.array([
        [align_results[r][ln][key] for ln in LAYER_NAMES]
        for r in hier_roi_sets
    ])
    im = ax.imshow(data, aspect='auto', cmap='YlOrRd', vmin=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(LAYER_NAMES)
    ax.set_yticks(range(4)); ax.set_yticklabels(list(hier_roi_sets))
    ax.set_title(f'{title} — ROI × CLIP Layer', fontsize=11)
    plt.colorbar(im, ax=ax)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{data[i, j]:.3f}',
                    ha='center', va='center', fontsize=8)
 
plt.tight_layout()
plt.savefig(OUT_DIR / "sec33_cka_rsa_heatmap.png",
            bbox_inches='tight', dpi=100)
plt.show()
plt.close()
 
# %%
# ── 3.3.7  Section 3.3 Summary Table ─────────────────────────────────────────
print("\n" + "=" * 90)
print("Section 3.3 — Top-1 Retrieval Accuracy by ROI × CLIP Layer Depth")
print(f"{'ROI':<25}" + "".join(f"  {ln:>8}" for ln in LAYER_NAMES))
print("-" * 90)
for roi_name in hier_roi_sets:
    row = f"{roi_name:<25}"
    for ln in LAYER_NAMES:
        row += f"  {hier_results[roi_name][ln]['top1']:>8.3f}"
    print(row)
print("=" * 90)
 
# %% [markdown]
# ## 4. Complete Final Summary
 
# %%
print("\n" + "█" * 80)
print("  COMPLETE RESULTS SUMMARY — Roll 2022114010 | SUBJ04")
print("█" * 80)
 
print("\n── Section 3.1: CNN Backbones (Whole Brain, Ridge Regression) ──")
print(f"{'Model':<22}{'Dim':>5}  {'Top-1':>7}  {'Top-5':>7}  "
      f"{'MedRnk':>8}  {'MRR':>7}  {'Cos':>7}")
for mname, r in cnn_results.items():
    mm = r['m_wb']
    print(f"{mname:<22}{r['dim']:>5}  {mm['top1']:>7.3f}  {mm['top5']:>7.3f}  "
          f"{mm['median_rank']:>8.1f}  {mm['mrr']:>7.3f}  "
          f"{r['cos_sim']:>7.3f}")
 
print("\n── Section 3.2: Foundation Models (Whole Brain, Ridge Regression) ──")
print(f"{'Model':<25}  {'Top-1':>7}  {'Top-5':>7}  "
      f"{'MedRnk':>8}  {'MRR':>7}  {'Cos':>7}")
for name, r in vlm_results.items():
    m = r['m']
    print(f"{name:<25}  {m['top1']:>7.3f}  {m['top5']:>7.3f}  "
          f"{m['median_rank']:>8.1f}  {m['mrr']:>7.3f}  {r['cos_sim']:>7.3f}")
print(f"{'CLIP RRF (joint)':<25}  {rrf_m['top1']:>7.3f}  "
      f"{rrf_m['top5']:>7.3f}  {rrf_m['median_rank']:>8.1f}  "
      f"{rrf_m['mrr']:>7.3f}  {'—':>7}")
 
print("\n── Section 3.3: Hierarchical (Top-1 by ROI × CLIP Layer) ──")
print(f"{'ROI':<25}" + "".join(f"  {ln:>8}" for ln in LAYER_NAMES))
for roi_name in hier_roi_sets:
    row = f"{roi_name:<25}"
    for ln in LAYER_NAMES:
        row += f"  {hier_results[roi_name][ln]['top1']:>8.3f}"
    print(row)
 
print(f"\nAll figures saved to : {OUT_DIR.resolve()}")
print("Done.")