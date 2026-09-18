#!/usr/bin/env bash
set -euo pipefail

# --- Beállítások ---
DATASET="7scenes"
#OUTDIR_ROOT="$1"
OUTDIR="$1"
SCENE="$2"
SEQ="$3"
STEP=${4:-$DEF_STEP}
LIMIT=${5:-$DEF_LIMIT}
#OUTDIR="${OUTDIR_ROOT}/${DATASET}/${SCENE}/${SEQ}"
RGB_PATH="/media/buvar/HBVCSSD/__DATA__/datasets/${DATASET}/${SCENE}/${SEQ}"
DEPTH_PATH="/media/buvar/HBVCSSD/__DATA__/datasets/${DATASET}/${SCENE}/${SEQ}"
RGB_PATTERN="*color.png"
DEPTH_PATTERN="*depth.png"
BASE=profile_cli
NSYS_OUT="$OUTDIR/${BASE}"
PY="python"
SCRIPT="vggt_main_pipeline_asi.py"
#ARGS=( --save-vis --save-poses --rgb-folder=${RGB_PATH} --depth-folder=${DEPTH_PATH} --rgb-pattern="${RGB_PATTERN}" --depth-pattern="${DEPTH_PATTERN}" --vis-path="${OUTDIR}/est_pcd.ply" --w2c-path="${OUTDIR}/est_w2c.npy" --c2w-path="${OUTDIR}/est_c2w.npy" --visualize)
ARGS=(--rgb-folder=${RGB_PATH} --depth-folder=${DEPTH_PATH} --rgb-pattern="${RGB_PATTERN}" --depth-pattern="${DEPTH_PATTERN}"  --lidar-far-plane=10.0 --num-of-imgs-to-use=${LIMIT} --step=${STEP})
#SCRIPT="dummy.py"
#ARGS=()


mkdir -p "$OUTDIR"

command -v nsys >/dev/null || { echo "HIBA: nsys nincs telepítve vagy nincs PATH-on."; exit 1; }
command -v /usr/bin/time >/dev/null || { echo "HIBA: /usr/bin/time nem található."; exit 1; }


# --- GPU memória csúcs mérés (nvidia-smi) háttérben ---
SMI_LOG="$OUTDIR/${BASE}_nvsmi.csv"
# 100 ms mintavétel; ha túl zajos, állítsd 200-500 ms-ra
#nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total \
#           --format=csv -lms 100 > "$SMI_LOG" &
#SMI_PID=$!

GPU_SAMPLING=false
if command -v nvidia-smi >/dev/null; then
  GPU_SAMPLING=true
  nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total \
             --format=csv -lms 100 > "$SMI_LOG" &
  SMI_PID=$!
fi

TIME_LOG="$OUTDIR/${BASE}_time.txt"
WALL="N/A"; MAXRSS_KB=""; MAXRSS_MB="N/A"; GPU_PEAK_MB="N/A"


echo "FUTTATAS INDUL!"

# Megjegyzés: ha nem kell CPU/osrt, hagyd ki az osrt-ot.
# Ha a CPU context switch warning zavar, add: --cpuctxsw=none
/usr/bin/time -v  -o "$TIME_LOG" \
nsys profile \
  --trace=cuda,osrt \
  --sample=none \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  --export=sqlite \
  -o "$NSYS_OUT" \
  $PY "$SCRIPT" "${ARGS[@]}" \
  &> "$OUTDIR/${BASE}_nsys_stdout.txt" || true

echo "FUTTATAS KESZ!"

# leállítjuk az nvidia-smi mintavételezést
if $GPU_SAMPLING; then
  [ -n "${SMI_PID:-}" ] && kill "$SMI_PID" 2>/dev/null || true
fi

# --- Nsight Systems stat táblák kinyerése (idők + méretek) ---
NSYS_REP="$(ls -1 ${NSYS_OUT}.nsys-rep ${NSYS_OUT}.qdrep 2>/dev/null | head -n1 || true)"
if [ -z "${NSYS_REP}" ]; then
  echo "HIBA: Hiányzik a riport fájl: ${NSYS_OUT}.nsys-rep vagy .qdrep"
  echo "NSYS STDOUT log:"
  sed -n '1,200p' "${OUTDIR}/${BASE}_nsys_stdout.txt"
  exit 2
fi


NSYS_SQLITE="${NSYS_OUT}.sqlite"

# --- Ellenőrzés: létrejött-e a .nsys-rep ---
if [[ ! -f "$NSYS_REP" ]]; then
  echo "HIBA: Hiányzik a riport fájl: $NSYS_REP"
echo "Nézd meg a futás kimenetét itt: ${OUTDIR}/${BASE}_nsys_stdout.txt"
  exit 2
fi

# Memóriaműveletek IDŐ összegzése
nsys stats --report gpumemtimesum --format csv --output "$OUTDIR/${BASE}_gpumemtimesum" "$NSYS_REP" 2>> "$OUTDIR/${BASE}_stats.log" || true
nsys stats --report gpumemsizesum --format csv --output "$OUTDIR/${BASE}_gpumemsizesum" "$NSYS_REP" 2>> "$OUTDIR/${BASE}_stats.log" || true


# --- Peak GPU memória kiszámítása az nvidia-smi logból ---
GPU_PEAK_MB=$(awk -F, 'NR>1{gsub(/[^0-9.]/,"",$5); if($5>max) max=$5} END{print (max==""?"N/A":max)}' "$SMI_LOG" 2>/dev/null || echo "N/A")

# --- Falióra idő és Max RSS kiolvasása a time -v kimenetből ---
WALL=$(awk -F': ' '/^(\t)?Elapsed \(wall clock\) time/{print $2}' "$TIME_LOG")
MAXRSS_KB=$(awk -F': ' '/^(\t)?Maximum resident set size/{print $2}' "$TIME_LOG")
MAXRSS_MB=$(awk -v kb="$MAXRSS_KB" 'BEGIN{printf("%.1f", kb/1024)}')

# Szebb MB formátum
if [[ -n "$MAXRSS_KB" ]]; then
  MAXRSS_MB=$(awk -v kb="$MAXRSS_KB" 'BEGIN{printf("%.1f", kb/1024)}')
else
  MAXRSS_MB="N/A"
fi


# --- Összefoglaló készítése ---
SUMMARY="$OUTDIR/${BASE}_SUMMARY.txt"
{
  echo "========= RÖVID ÖSSZEFOGLALÓ ========="
  echo "Falióra idő (wall-clock):      $WALL"
  echo "Folyamat RAM csúcs (MaxRSS):   ${MAXRSS_MB} MB"
  echo "GPU memória csúcs (nvidia-smi): ${GPU_PEAK_MB} MiB"
  echo
  echo "Nsight Systems riport fájlok:"
  echo "  - $NSYS_REP"
  echo "  - $NSYS_SQLITE"
  echo "  - $OUTDIR/${BASE}_gpumemtimesum.csv"
  echo "  - $OUTDIR/${BASE}_gpumemsizesum.csv"
  echo
  echo "Megjegyzés:"
  echo " - A gpumemtimesum/gpumemsizesum a CUDA memcpy/memset műveletek összesített idejét és méretét adja."
  echo " - A falióra idő és MaxRSS a /usr/bin/time -v kimenetéből van."
  echo " - A GPU csúcs memória nvidia-smi mintavételezésből (100 ms lépés)."
} | tee "$SUMMARY"

echo
echo "KÉSZ. Nézd meg az összefoglalót itt: $SUMMARY"

