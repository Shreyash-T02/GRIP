"""Corpus-probe clips (check 1): same layout as worldmodel/clips.py, from a LeRobot v2.1 repo in Visionary's corpus."""
import sys, json, numpy as np, pyarrow.parquet as pq, av
root, out = sys.argv[1], sys.argv[2]; C, G, S = 4, 10, 6
st = json.load(open('/home/thorats/ext/hf/so101-world-model-v1/normalizers/so101_action_stats.json'))
res = {}
for k, ep in enumerate(range(4)):
    t = pq.read_table(f'{root}/data/chunk-000/episode_{ep:06d}.parquet').to_pydict()
    A = np.array(t["action"]).astype(np.float32)
    if k == 0: print('action min', A.min(0).round(0), 'max', A.max(0).round(0), '\nwm q01', np.round(st['q01']), 'q99', np.round(st['q99']))
    g = A[:, 5]; thr = (g.max() + g.min()) / 2
    opened = np.where(g > thr)[0][0]; tc = opened + np.where(g[opened:] < thr)[0][0]   # first close after first open
    tp = tc - 15; idx = [tp - S * i for i in range(C - 1, -1, -1)] + [tp + S * i for i in range(1, G + 1)]
    assert idx[0] - S >= 0 and idx[-1] < len(A), (ep, tc)
    want = set(idx); fr = {}
    with av.open(f'{root}/videos/chunk-000/observation.images.front/episode_{ep:06d}.mp4') as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want: fr[i] = f.to_ndarray(format='rgb24')
            if i > idx[-1]: break
    res[f'{k}/frames'] = np.stack([fr[i] for i in idx])[None]
    res[f'{k}/actions'] = A[[idx[0] - S] + idx]; res[f'{k}/n_ctx'] = np.array(C)
    res[f'{k}/attempt_id'] = np.array(f'jonhpark_ep{ep}_tc{tc}'); res[f'{k}/label'] = np.array('corpus')
    print(ep, 'close at', tc, 'frames', res[f'{k}/frames'].shape)
np.savez_compressed(out, **res)
