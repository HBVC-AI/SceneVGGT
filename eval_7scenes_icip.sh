#!/usr/bin/env bash
set -euo pipefail

DATASET="7scenes"
DATASET_ROOT="$1"
OUTDIR_ROOT="$2"
SCENE="$3"
SEQ="$4"
DEF_LIMIT=-1
DEF_STEP=1
STEP=${4:-$DEF_STEP}
LIMIT=${5:-$DEF_LIMIT}
LIMIT_OURS=$((${LIMIT}))
OUTDIR="${OUTDIR_ROOT}/${DATASET}/${SCENE}/${SEQ}"
RGB_PATH="${DATASET_ROOT}/datasets/${DATASET}/${SCENE}/${SEQ}"
DEPTH_PATH="${DATASET_ROOT}/datasets/${DATASET}/${SCENE}/${SEQ}"
POSE_PATH="${DATASET_ROOT}/datasets/${DATASET}/${SCENE}/${SEQ}"
RGB_PATTERN="*color.png"
DEPTH_PATTERN="*depth.png"

EST_PCD="${OUTDIR}/est_pcd.ply"
EST_W2C="${OUTDIR}/est_w2c.npy"
EST_C2W="${OUTDIR}/est_c2w.npy"
GT_PCD="${OUTDIR}/gt_pcd.ply"
DATASET_CODE="7scenes"

CHAMFER="${OUTDIR}/chamfer.txt"
APE="${OUTDIR}/ape.txt"

echo "scene: ${SCENE}, ${SEQ}"

mkdir -p "$OUTDIR"

#running profiler
bash ./eval_icip/run_profile_7scenes.sh "${OUTDIR}" "${SCENE}" "${SEQ}" ${STEP} ${LIMIT_OURS}

#generating est pcd
python demo.py --save-vis --save-poses --rgb-folder=${RGB_PATH} --depth-folder=${DEPTH_PATH} --rgb-pattern="${RGB_PATTERN}" --depth-pattern="${DEPTH_PATTERN}" --vis-path="${EST_PCD}" --w2c-path="${EST_W2C}" --c2w-path="${EST_C2W}" --lidar-far-plane=10.0 --num-of-imgs-to-use=${LIMIT_OURS} --step=${STEP}

#generating gt pcd
#python eval_icip/generate_7scenes_pcd.py "${POSE_PATH}" "${GT_PCD}" --vis
python eval_icip/generate_7scenes_pcd.py "${POSE_PATH}" "${GT_PCD}" --limit=${LIMIT} --step=${STEP}
#python eval_icip/generate_7scenes_pcd.py "${POSE_PATH}" "${GT_PCD}" --limit=${LIMIT} --step=${STEP} --vis

#chamfer distance
#python eval_icip/pcd_chamfer.py "${EST_PCD}" "${GT_PCD}" "${EST_C2W}" "${POSE_PATH}" --input="${DATASET_CODE}" --vis > "${CHAMFER}"
python eval_icip/pcd_chamfer.py "${EST_PCD}" "${GT_PCD}" "${EST_C2W}" "${POSE_PATH}" --input="${DATASET_CODE}" > "${CHAMFER}"

#ape
python eval_icip/pose_ape.py "${EST_C2W}" "${POSE_PATH}" --limit=${LIMIT} --step=${STEP} --input="${DATASET_CODE}" > "${APE}"
