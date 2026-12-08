"""
Evaluate ECOS predictions with the DAVIS-2017 semi-supervised protocol (J, F, J&F).

Per object, J (region IoU) and F (boundary F-measure, bound_th=0.008) are computed on every frame
except the first (given) and the last one, then averaged over frames. The reported means are averaged
over all objects, as in the official toolkit. The metric functions follow davis2017-evaluation
(https://github.com/davisvideochallenge/davis2017-evaluation, BSD-3-Clause).

Predictions are the indexed PNGs written by inference.py: <results>/<sequence>/<frame:05d>.png, where
value k is the k-th object of the first-frame annotation in ascending label order (the order used by
DataTest / ToOnehot).

Usage:
    python eval_davis.py --data_root /path/to/EventData --results results/EOS
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import disk


def db_eval_iou(annotation, segmentation, void_pixels):
    inters = np.sum(segmentation & annotation & ~void_pixels)
    union = np.sum((segmentation | annotation) & ~void_pixels)
    return 1.0 if np.isclose(union, 0) else inters / union


def seg2bmap(seg):
    seg = seg.astype(bool)
    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def db_eval_boundary(annotation, segmentation, void_pixels, bound_th=0.008):
    bound_pix = bound_th if bound_th >= 1 else np.ceil(bound_th * np.linalg.norm(segmentation.shape))
    fg_boundary = seg2bmap(segmentation & ~void_pixels)
    gt_boundary = seg2bmap(annotation & ~void_pixels)
    kernel = disk(bound_pix).astype(np.uint8)
    fg_dil = cv2.dilate(fg_boundary.astype(np.uint8), kernel)
    gt_dil = cv2.dilate(gt_boundary.astype(np.uint8), kernel)
    gt_match = gt_boundary * fg_dil
    fg_match = fg_boundary * gt_dil
    n_fg = np.sum(fg_boundary)
    n_gt = np.sum(gt_boundary)
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1, 0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0, 1
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1, 1
    else:
        precision = np.sum(fg_match) / float(n_fg)
        recall = np.sum(gt_match) / float(n_gt)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def read_label(path):
    label = np.array(Image.open(path))
    if label.ndim != 2:
        raise ValueError(f'{path}: expected an indexed (P/L) mask, got shape {label.shape}')
    return label


def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def eval_sequence(root, entry, label_mode, pred_dir, max_objects):
    n_frames = entry['event_len']
    gt_paths = [os.path.join(root, p) for p in entry[label_mode][:n_frames]]
    first = read_label(gt_paths[0])
    obj_ids = [int(v) for v in np.unique(first) if v not in (0, 255)][:max_objects]
    frame_ids = list(range(1, n_frames - 1))
    J = np.full((len(obj_ids), len(frame_ids)), np.nan)
    F = np.full((len(obj_ids), len(frame_ids)), np.nan)
    for t, i in enumerate(frame_ids):
        gt = read_label(gt_paths[i])
        pred = read_label(os.path.join(pred_dir, f'{i:05d}.png'))
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        void = gt == 255
        for k, obj_id in enumerate(obj_ids):
            g = gt == obj_id
            p = pred == k + 1
            J[k, t] = db_eval_iou(g, p, void)
            F[k, t] = db_eval_boundary(g, p, void)
    return obj_ids, J, F


def summarize(rows, seqs):
    rows = [r for r in rows if r['sequence'] in seqs]
    if not rows:
        return None
    J = float(np.mean([r['J'] for r in rows]))
    F = float(np.mean([r['F'] for r in rows]))
    per_seq = [np.mean([(r['J'] + r['F']) / 2 for r in rows if r['sequence'] == s]) for s in seqs
               if any(r['sequence'] == s for r in rows)]
    return {'sequences': len(per_seq), 'objects': len(rows), 'J&F': (J + F) / 2, 'J': J, 'F': F,
            'J&F_per_sequence_mean': float(np.mean(per_seq))}


def main():
    parser = argparse.ArgumentParser('DAVIS-style J&F evaluation for ECOS predictions')
    parser.add_argument('--data_root', required=True, help='dataset root containing data.json and split files')
    parser.add_argument('--results', required=True, help='directory written by inference.py --results')
    parser.add_argument('--imset', default='event_test.txt', help='sequence list to evaluate')
    parser.add_argument('--label_mode', default='event_label_format', help='annotation key in data.json')
    parser.add_argument('--max_objects', type=int, default=10, help='objects per sequence used by inference')
    args = parser.parse_args()

    with open(os.path.join(args.data_root, 'data.json')) as f:
        data = json.load(f)
    seqs = [s for s in read_list(os.path.join(args.data_root, args.imset)) if data[s]['event_len'] > 1]

    rows, missing, too_short = [], [], []
    for seq in seqs:
        pred_dir = os.path.join(args.results, seq)
        try:
            obj_ids, J, F = eval_sequence(args.data_root, data[seq], args.label_mode, pred_dir, args.max_objects)
        except FileNotFoundError as e:
            missing.append(f'{seq} ({e.filename})')
            continue
        if J.shape[1] == 0:
            too_short.append(seq)
            continue
        for k, obj_id in enumerate(obj_ids):
            rows.append({'sequence': seq, 'object': obj_id, 'frames': J.shape[1],
                         'J': float(np.mean(J[k])), 'F': float(np.mean(F[k]))})

    subsets = {'all': seqs}
    for name, split in (('camera_moving', 'event_camera_test.txt'), ('object_moving', 'event_object_test.txt')):
        path = os.path.join(args.data_root, split)
        if os.path.exists(path):
            subsets[name] = [s for s in read_list(path) if s in seqs]
    summary = {name: summarize(rows, s) for name, s in subsets.items()}
    summary['missing_sequences'] = missing
    summary['skipped_too_short'] = too_short

    with open(os.path.join(args.results, 'eval_per_object.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['sequence', 'object', 'frames', 'J', 'F'])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.results, 'eval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'{"subset":<15}{"seqs":>6}{"objs":>6}{"J&F":>8}{"J":>8}{"F":>8}{"J&F(seq)":>10}')
    for name in subsets:
        s = summary[name]
        if s:
            print(f'{name:<15}{s["sequences"]:>6}{s["objects"]:>6}{s["J&F"]:>8.3f}{s["J"]:>8.3f}{s["F"]:>8.3f}'
                  f'{s["J&F_per_sequence_mean"]:>10.3f}')
    if missing:
        print(f'missing predictions for {len(missing)} sequence(s): {", ".join(missing[:5])}')
    if too_short:
        print(f'skipped {len(too_short)} sequence(s) with no frame between the first and the last')


if __name__ == '__main__':
    main()
