#!/usr/bin/env bash
#SBATCH --job-name=snowfl_cifar
#SBATCH --time=02:55:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=%x_%j.out
set -uo pipefail
cd "${SNOWFL_REPO:-$PWD}"
if [ "${SNOWFL_VENV:-0}" = "1" ]; then
  [ -n "${SNOWFL_MODULES:-}" ] && module load $SNOWFL_MODULES
  source "${SNOWFL_VENV_PATH:-$PWD/venv}/bin/activate"
  export NVIDIA_TF32_OVERRIDE=0
  export TMPDIR="/tmp/ray_${SLURM_JOB_ID:-$$}_g${CUDA_VISIBLE_DEVICES:-0}"; mkdir -p "$TMPDIR"
  PYRUN=(python3.8)
else
  _APPT="${SNOWFL_APPT:-apptainer}"
  _SIF="${SNOWFL_SIF:-$PWD/snowfl.sif}"
  if [ "${SNOWFL_PACK:-0}" = "1" ]; then
    export NVIDIA_TF32_OVERRIDE=0
    export TMPDIR="/tmp/ray_${SLURM_JOB_ID:-$$}_s${SNOWFL_RAY_SLOT:-g${CUDA_VISIBLE_DEVICES:-0}}"; mkdir -p "$TMPDIR"
    export APPTAINERENV_TMPDIR="$TMPDIR" APPTAINERENV_NVIDIA_TF32_OVERRIDE=0
  fi
  PYRUN=("${_APPT}" exec --nv --bind "${SNOWFL_BIND:-$PWD}" "${_SIF}" python3.8)
fi

unset SNOWFL_SNIP_PREFIX SNOWFL_SNIP_FORCE_PREFIX SNOWFL_SNIP_NOSCALER \
      APPTAINERENV_SNOWFL_SNIP_PREFIX APPTAINERENV_SNOWFL_SNIP_FORCE_PREFIX APPTAINERENV_SNOWFL_SNIP_NOSCALER 2>/dev/null || true

CELL="${SNOWFL_CELL:?missing SNOWFL_CELL}"; ABL="${SNOWFL_ABL:-full}"; SEED="${SNOWFL_SEED:-15}"
NR="${SNOWFL_NUM_ROUNDS:-200}"; MC="${SNOWFL_MAXCONC:-8}"; TE="${SNOWFL_TEST_EVERY:-10}"
case "$CELL" in
  c10a01) CFG=cifar10.yaml;  A=0.1; DIR=cifar10_a0.1;  NC=10  ;;
  c10a05) CFG=cifar10.yaml;  A=0.5; DIR=cifar10_a0.5;  NC=10  ;;
  c100a01) CFG=cifar100.yaml; A=0.1; DIR=cifar100_a0.1; NC=100 ;;
  c100a05) CFG=cifar100.yaml; A=0.5; DIR=cifar100_a0.5; NC=100 ;;
  *) echo "[FAIL] cell=$CELL"; exit 1 ;;
esac

G="${SNOWFL_G:-4}"
case "$G" in
  3) NEXITS=3; EE="[15,35,-1]";       WIDTH="[0.5,0.7,1.0]";
     PRUNE_DEF="['snip','snip','none']";                SCALE_DEF="['scale','scale','scale']";                 SYNFLOW_DEF="['synflow','synflow','none']" ;;
  4) NEXITS=4; EE="[23,32,43,-1]";    WIDTH="[0.5,0.625,0.797,1.0]";
     PRUNE_DEF="['snip','snip','snip','none']";          SCALE_DEF="['scale','scale','scale','scale']";          SYNFLOW_DEF="['synflow','synflow','synflow','none']" ;;
  5) NEXITS=5; EE="[10,22,34,46,-1]"; WIDTH="[0.36,0.5,0.67,0.83,1.0]";
     PRUNE_DEF="['snip','snip','snip','snip','none']";   SCALE_DEF="['scale','scale','scale','scale','scale']";  SYNFLOW_DEF="['synflow','synflow','synflow','synflow','none']" ;;
  *) echo "[FAIL] G=$G (must be 3|4|5)"; exit 1 ;;
esac

[ -n "${SNOWFL_WIDTH:-}" ] && WIDTH="${SNOWFL_WIDTH}"
[ -n "${SNOWFL_EE:-}" ]    && EE="${SNOWFL_EE}"

PRUNE="$PRUNE_DEF"
OWENEN=True
OWENSCHED="${SNOWFL_OWENSCHED:-True}"
VALCLASS="src.server.strategies.valuations.OwenMC"
OWENW="${SNOWFL_OWENW:-30}"
ADD=False
EMA="${SNOWFL_EMA_DECAY:-0.1}"; IDLE=0.0
REG="${SNOWFL_REGROUP:-10}"
MINSTAY=10; WARM=2
NPERM="${SNOWFL_NPERM:-256}"
SBN=True
[ "${SNOWFL_ABL_SERVER_BN:-0}" = "1" ] && SBN=False
[ -n "${SNOWFL_BN_MODE:-}" ] && SBN=False
EXTRAVAL=()
PREFIX_ENV=""

: "${SNOWFL_SNIP_BUDGET:=global}"
: "${SNOWFL_SNIP_SALIENCY:=taylor_bn}"
: "${SNOWFL_SNIP_BUDGET_NORM:=0}"
: "${SNOWFL_SNIP_WARMUP:=10}"
: "${SNOWFL_SNIP_BUDGET_MINFRAC:=0.30}"
: "${SNOWFL_USE_TARGET:=True}"
: "${SNOWFL_OWEN_HONOR_CLI_REGROUP:=1}"
: "${SNOWFL_FLOOR_SCALE:=0.0}"
: "${SNOWFL_SEED_LOADERS:=1}"
: "${SNOWFL_OWEN_SHALLOW_FLOOR:=0.20}"
: "${SNOWFL_DEEP_COVER_MIN:=2}"
: "${SNOWFL_DEEP_COVER_LEGACY:=0}"
export APPTAINERENV_SNOWFL_SNIP_BUDGET_NORM="$SNOWFL_SNIP_BUDGET_NORM"
export APPTAINERENV_SNOWFL_SEED_LOADERS="$SNOWFL_SEED_LOADERS"
export APPTAINERENV_SNOWFL_OWEN_SHALLOW_FLOOR="$SNOWFL_OWEN_SHALLOW_FLOOR"
export APPTAINERENV_SNOWFL_DEEP_COVER_MIN="$SNOWFL_DEEP_COVER_MIN"
export SNOWFL_DEEP_COVER_LEGACY; export APPTAINERENV_SNOWFL_DEEP_COVER_LEGACY="$SNOWFL_DEEP_COVER_LEGACY"
echo "[DEEP-COVER] MIN=$SNOWFL_DEEP_COVER_MIN LEGACY=$SNOWFL_DEEP_COVER_LEGACY"
echo "[CONFIG] SNIP{BUDGET=$SNOWFL_SNIP_BUDGET SALIENCY=$SNOWFL_SNIP_SALIENCY NORM=$SNOWFL_SNIP_BUDGET_NORM WARMUP=$SNOWFL_SNIP_WARMUP MINFRAC=$SNOWFL_SNIP_BUDGET_MINFRAC} OWEN{use_target=$SNOWFL_USE_TARGET honor_cli_regroup=$SNOWFL_OWEN_HONOR_CLI_REGROUP per_exit_floor_scale=$SNOWFL_FLOOR_SCALE shallow_floor=$SNOWFL_OWEN_SHALLOW_FLOOR deep_cover_min=$SNOWFL_DEEP_COVER_MIN} NOISE{seed_loaders=$SNOWFL_SEED_LOADERS}"

case "$ABL" in
  full|snip) ;;
  wo_snip)   PRUNE="$SCALE_DEF" ;;
  scale)     PRUNE="$SCALE_DEF" ;;
  synflow)   PRUNE="$SYNFLOW_DEF" ;;
  wo_bn)     export SNOWFL_SNIP_NO_BN_RECAL=1 APPTAINERENV_SNOWFL_SNIP_NO_BN_RECAL=1 ;;
  wo_regroup) REG=9999; MINSTAY=9999 ;;
  wo_owen|uniform) OWENW=9999 ;;
  minimal)   OWENEN=False ;;
  owenonly)  PRUNE="$SCALE_DEF"; { [ "${SNOWFL_ABL_SERVER_BN:-0}" = "1" ] || [ -n "${SNOWFL_BN_MODE:-}" ]; } || SBN=True ;;
  owenselect) PRUNE="$SCALE_DEF"; OWENW=9999; REG=9999; MINSTAY=9999; { [ "${SNOWFL_ABL_SERVER_BN:-0}" = "1" ] || [ -n "${SNOWFL_BN_MODE:-}" ]; } || SBN=True ;;
  owenfull)  PRUNE="$SCALE_DEF"; OWENW=9999; { [ "${SNOWFL_ABL_SERVER_BN:-0}" = "1" ] || [ -n "${SNOWFL_BN_MODE:-}" ]; } || SBN=True ;;
  nothing)   PRUNE="$SCALE_DEF"; OWENEN=False; { [ "${SNOWFL_ABL_SERVER_BN:-0}" = "1" ] || [ -n "${SNOWFL_BN_MODE:-}" ]; } || SBN=True ;;
  sniponly)  OWENEN=False; { [ "${SNOWFL_ABL_SERVER_BN:-0}" = "1" ] || [ -n "${SNOWFL_BN_MODE:-}" ]; } || SBN=True ;;
  sniponly_prefix) OWENEN=False; SBN=True; export SNOWFL_SNIP_PREFIX=1 APPTAINERENV_SNOWFL_SNIP_PREFIX=1; PREFIX_ENV=1 ;;
  additive)  VALCLASS="src.server.strategies.valuations.ShapleyMC"; EXTRAVAL=(server.strategy.valuation.args.similarity_metric=cosine); OWENSCHED=False ;;
  norm)      VALCLASS="src.server.strategies.valuations.NormBasedValuation"; OWENSCHED=False ;;
  align)     VALCLASS="src.server.strategies.valuations.LossBasedValuation"; OWENSCHED=False ;;
  owen_nosmooth) EMA=0.0; IDLE=0.0; REG=9999; MINSTAY=9999; WARM=0 ;;
  *) echo "[FAIL] ABL=$ABL (full|wo_snip|scale|synflow|wo_bn|wo_regroup|wo_owen|uniform|minimal|owenonly|sniponly|sniponly_prefix|nothing|additive|norm|align|owen_nosmooth)"; exit 1 ;;
esac

VR_ARGS=""
if [ -n "${SNOWFL_VALRATIO:-}" ]; then
  VR_ARGS="data.args.val_ratio=${SNOWFL_VALRATIO} data.args.dataset_fl_root=./datasets/FL/${DIR}_vr${SNOWFL_VALRATIO}_S${SEED}"
fi

TAG="ABL_${ABL}${SNOWFL_G:+_G${SNOWFL_G}}${SNOWFL_NPERM:+_M${SNOWFL_NPERM}}${SNOWFL_REGROUP:+_T${SNOWFL_REGROUP}}${SNOWFL_GAMMA:+_g${SNOWFL_GAMMA}}${SNOWFL_ALPHA:+_a${SNOWFL_ALPHA}}${SNOWFL_VALRATIO:+_vr${SNOWFL_VALRATIO}}${SNOWFL_MINFIT:+_mf${SNOWFL_MINFIT}}${SNOWFL_LDA:+_lda${SNOWFL_LDA}}${SNOWFL_TAG:+_${SNOWFL_TAG}}"
RD="${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/${TAG}_${CELL}_S${SEED}_T${NR}"; mkdir -p "$RD/models"
SAVE="results_snowfl/${DIR}/${TAG}_S${SEED}_T${NR}.pkl"
RD_OLD="${SNOWFL_SCRATCH:-$PWD}/snowfl_runs/${TAG}_${CELL}_S${SEED}"
if [ ! -f "$RD/models/last_round_saved.pkl" ] && [ -f "$RD_OLD/models/last_round_saved.pkl" ] && [ -f "$SAVE" ]; then
  echo "[RUNDIR-NR][MIGRATE] adopting legacy rundir $RD_OLD -> $RD"; rm -rf "$RD"; mv "$RD_OLD" "$RD"; mkdir -p "$RD/models"
fi
if [ -f "$RD/models/last_round_saved.pkl" ] && [ -f "$SAVE" ]; then echo "[RESUME] $TAG"
elif [ -f "$RD/models/last_round_saved.pkl" ]; then echo "[STALE-CKPT no result pkl] $TAG -> wipe + rerun FRESH"; rm -rf "$RD"; mkdir -p "$RD/models"; rm -f "$SAVE.lock"
else rm -f "$SAVE" "$SAVE.lock"; echo "[FRESH] $TAG"; fi

FULLRESUME_ARGS=""
if [ "${SNOWFL_FULL_RESUME:-0}" = "1" ]; then
  _CKPT="$RD/models/strat_ckpt"; mkdir -p "$_CKPT"
  FULLRESUME_ARGS="server.strategy.args.checkpoint_dir=${_CKPT} server.strategy.args.checkpoint_every=1"
  export APPTAINERENV_SNOWFL_FULL_RESUME=1
  if [ -f "$_CKPT/latest.pt" ]; then
    FULLRESUME_ARGS="$FULLRESUME_ARGS server.strategy.args.load_checkpoint_path=${_CKPT}/latest.pt"
    echo "[FULL-RESUME] restoring strategy state (+RNG stream) from $_CKPT/latest.pt"
  fi
fi

MF="${SNOWFL_MINFIT:-10}"; LDA="${SNOWFL_LDA:-$A}"; XARGS="${SNOWFL_XARGS:-}"

BASE="app.run.test_every_n=${TE} app.run.num_rounds=${NR} app.run.lr_decay_total_steps=${NR} app.run.save_every_n=10 ${SNOWFL_SNIP_REFRESH:+app.args.snip_refresh_every=${SNOWFL_SNIP_REFRESH} }\
vram=${SNOWFL_VRAM:-3000} server.strategy.args.min_fit_clients=${MF} simulation.num_clients=100 simulation.max_concurrent_clients=${MC} \
wandb_args.mode=disabled models.net.args.no_of_exits=${NEXITS} seed=${SEED} data.args.reset=False \
app.eval_fn.batch_size=${SNOWFL_EVAL_BS:-16}"

COMMON="models.net.args.ee_layer_locations=${EE} app.args.width_scaling=${WIDTH} \
server.strategy.args.owen_enabled=${OWENEN} \
app.args.training_loss=inclusive app.args.send_full_local_state=False \
app.client.args.kl_loss=${SNOWFL_KL_LOSS:-forward} app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=${SNOWFL_KL_WEIGHT:-0.05} \
app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular \
server.strategy.class=src.server.strategies.SNOWFLFedAvg \
app.client.class=src.apps.clients.SNOWFLClassificationClient app.class=src.apps.SNOWFLClassificationApp \
server.strategy.args.runtime_owen_schedule=${OWENSCHED} server.strategy.args.owen_agg_warmup=${OWENW} \
server.strategy.args.owen_decouple_schedule=${SNOWFL_OWEN_DECOUPLE:-False} \
server.strategy.args.per_exit_floor_scale=${SNOWFL_FLOOR_SCALE:-0.0} \
server.strategy.args.owen_clip_floor=${SNOWFL_OWEN_CLIP_FLOOR:-0.1} server.strategy.args.owen_clip_ceil=${SNOWFL_OWEN_CLIP_CEIL:-10} \
server.strategy.args.owen_agg_mode=${SNOWFL_AGG_MODE:-clip} \
server.strategy.args.owen_agg_tau=${SNOWFL_AGG_TAU:-1.0} server.strategy.args.owen_agg_ramp_rounds=${SNOWFL_AGG_RAMP:-50}"

if [ "$SBN" = "True" ]; then
  BN="app.args.static_bn=True server.strategy.args.bn_sync_every=0 server.strategy.args.bn_bootstrap=False server.strategy.args.bn_on_regroup=False"
elif [ "${SNOWFL_BN_MODE:-}" = "tier_batchstat" ]; then
  BN="app.args.static_bn=False server.strategy.args.bn_sync_every=5 server.strategy.args.bn_bootstrap=False server.strategy.args.bn_on_regroup=False server.strategy.args.bn_calib_source=val server.strategy.args.bn_calib_batches=${SNOWFL_BN_CALIB_BATCHES:-320}"
  export APPTAINERENV_SNOWFL_BN_MODE=tier_batchstat
  export SNOWFL_BN_DEEPEST_BATCHSTAT=1 APPTAINERENV_SNOWFL_BN_DEEPEST_BATCHSTAT=1
else
  BN="app.args.static_bn=False server.strategy.args.bn_sync_every=5 server.strategy.args.bn_bootstrap=False server.strategy.args.bn_on_regroup=False server.strategy.args.bn_calib_source=val server.strategy.args.bn_calib_batches=320"
  [ "${SNOWFL_BN_SERVER_RECAL_FORCE:-0}" = "1" ] && export APPTAINERENV_SNOWFL_BN_SERVER_RECAL=1
fi

VAL="server.strategy.valuation.class=${VALCLASS} server.strategy.valuation.args.model_name=net \
server.strategy.valuation.args.num_classes=${NC} server.strategy.valuation.args.similarity=cosine \
server.strategy.valuation.args.aggressive_mode=False server.strategy.valuation.args.use_target_in_shapley=${SNOWFL_USE_TARGET:-True} \
server.strategy.valuation.args.gamma=${SNOWFL_GAMMA:-0.99} server.strategy.valuation.args.temp0=${SNOWFL_OWEN_TEMP:-0.10} server.strategy.valuation.args.temp1=${SNOWFL_OWEN_TEMP:-0.10} \
server.strategy.valuation.args.beta0=1.8 server.strategy.valuation.args.beta1=2.2 server.strategy.valuation.args.alpha=${SNOWFL_ALPHA:-0.05} \
server.strategy.valuation.args.lam=0.02 server.strategy.valuation.args.additive_utility=${ADD} \
server.strategy.valuation.args.ema_decay=${EMA} server.strategy.valuation.args.idle_ema=${IDLE} \
server.strategy.valuation.args.regroup_every=${REG} server.strategy.valuation.args.regroup_freeze_after=${SNOWFL_FREEZE:-0} server.strategy.valuation.args.min_stay_rounds=${MINSTAY} \
server.strategy.valuation.args.warmup_rounds=${WARM} server.strategy.valuation.args.n_perm=${NPERM} \
server.strategy.valuation.args.neutral_value=1.0 server.strategy.valuation.args.normalize_round=${SNOWFL_OWEN_NORMALIZE:-True} \
server.strategy.valuation.args.strict_equal_groups=${SNOWFL_STRICT_EQ:-True} \
server.strategy.valuation.args.map_best_to_deepest=${SNOWFL_MAP_BEST:-True}"

[ -n "${SNOWFL_SNIP_WARMUP:-}" ] && export APPTAINERENV_SNOWFL_SNIP_WARMUP="$SNOWFL_SNIP_WARMUP"
if [[ "$PRUNE" == *snip* ]]; then
  : "${SNOWFL_SNIP_LAYERWISE_PREFIX:=0}"; : "${SNOWFL_EVAL_NO_HARDPRUNE:=1}"
fi
[ -n "${SNOWFL_SNIP_LAYERWISE_PREFIX:-}" ] && export APPTAINERENV_SNOWFL_SNIP_LAYERWISE_PREFIX="$SNOWFL_SNIP_LAYERWISE_PREFIX"
[ -n "${SNOWFL_EVAL_NO_HARDPRUNE:-}" ] && export APPTAINERENV_SNOWFL_EVAL_NO_HARDPRUNE="$SNOWFL_EVAL_NO_HARDPRUNE"
if [[ "$PRUNE" == *snip* ]]; then : "${SNOWFL_SNIP_GLOBAL_BUDGET:=0}"; fi
[ -n "${SNOWFL_SNIP_GLOBAL_BUDGET:-}" ] && export APPTAINERENV_SNOWFL_SNIP_GLOBAL_BUDGET="$SNOWFL_SNIP_GLOBAL_BUDGET"
[ -n "${SNOWFL_SNIP_PERBLOCK:-}" ] && export APPTAINERENV_SNOWFL_SNIP_PERBLOCK="$SNOWFL_SNIP_PERBLOCK"
[ -n "${SNOWFL_SNIP_PEREXIT:-}" ] && export APPTAINERENV_SNOWFL_SNIP_PEREXIT="$SNOWFL_SNIP_PEREXIT"
[ -n "${SNOWFL_EVAL_SBN_POP:-}" ] && export APPTAINERENV_SNOWFL_EVAL_SBN_POP="$SNOWFL_EVAL_SBN_POP"
[ -n "${SNOWFL_EVAL_SBN_POP_SRC:-}" ] && export APPTAINERENV_SNOWFL_EVAL_SBN_POP_SRC="$SNOWFL_EVAL_SBN_POP_SRC"
[ -n "${SNOWFL_EVAL_SBN_POP_NARROW:-}" ] && export APPTAINERENV_SNOWFL_EVAL_SBN_POP_NARROW="$SNOWFL_EVAL_SBN_POP_NARROW"
[ -n "${SNOWFL_SNIP_FORCE_SCALE_MASK:-}" ] && export APPTAINERENV_SNOWFL_SNIP_FORCE_SCALE_MASK="$SNOWFL_SNIP_FORCE_SCALE_MASK"
[ -n "${SNOWFL_SERVER_EMA:-}" ] && export APPTAINERENV_SNOWFL_SERVER_EMA="$SNOWFL_SERVER_EMA"
[ -n "${SNOWFL_EMA_COVER_GATE:-}" ] && export APPTAINERENV_SNOWFL_EMA_COVER_GATE="$SNOWFL_EMA_COVER_GATE"
[ -n "${SNOWFL_EMA_GATE_SNIPAWARE:-}" ] && export APPTAINERENV_SNOWFL_EMA_GATE_SNIPAWARE="$SNOWFL_EMA_GATE_SNIPAWARE"
[ -n "${SNOWFL_EMA_GATE_QUANTILE:-}" ] && export APPTAINERENV_SNOWFL_EMA_GATE_QUANTILE="$SNOWFL_EMA_GATE_QUANTILE"
[ -n "${SNOWFL_OWEN_SELECT:-}" ] && export APPTAINERENV_SNOWFL_OWEN_SELECT="$SNOWFL_OWEN_SELECT"
[ -n "${SNOWFL_OWEN_SELECT_EPS:-}" ] && export APPTAINERENV_SNOWFL_OWEN_SELECT_EPS="$SNOWFL_OWEN_SELECT_EPS"
[ -n "${SNOWFL_OWEN_UCB_C:-}" ] && export APPTAINERENV_SNOWFL_OWEN_UCB_C="$SNOWFL_OWEN_UCB_C"
[ -n "${SNOWFL_OWEN_AGE_CAP:-}" ] && export APPTAINERENV_SNOWFL_OWEN_AGE_CAP="$SNOWFL_OWEN_AGE_CAP"
[ -n "${SNOWFL_EMA_GATE_RAWCOV:-}" ] && export APPTAINERENV_SNOWFL_EMA_GATE_RAWCOV="$SNOWFL_EMA_GATE_RAWCOV"
[ -n "${SNOWFL_EMA_DISP_GATE:-}" ] && export APPTAINERENV_SNOWFL_EMA_DISP_GATE="$SNOWFL_EMA_DISP_GATE"
[ -n "${SNOWFL_EMA_DISP_PCTL:-}" ] && export APPTAINERENV_SNOWFL_EMA_DISP_PCTL="$SNOWFL_EMA_DISP_PCTL"
[ -n "${SNOWFL_OWEN_HONOR_CLI_REGROUP:-}" ] && export APPTAINERENV_SNOWFL_OWEN_HONOR_CLI_REGROUP="$SNOWFL_OWEN_HONOR_CLI_REGROUP"
[ -n "${SNOWFL_BN_TIER_SAFE:-}" ] && export APPTAINERENV_SNOWFL_BN_TIER_SAFE="$SNOWFL_BN_TIER_SAFE"
[ -n "${SNOWFL_DEEP_STAB:-}" ] && export APPTAINERENV_SNOWFL_DEEP_STAB="$SNOWFL_DEEP_STAB"
[ -n "${SNOWFL_DEEP_STAB_KD:-}" ] && export APPTAINERENV_SNOWFL_DEEP_STAB_KD="$SNOWFL_DEEP_STAB_KD"
[ -n "${SNOWFL_SNIP_DIAG:-}" ] && export APPTAINERENV_SNOWFL_SNIP_DIAG="$SNOWFL_SNIP_DIAG"
[ -n "${SNOWFL_SNIP_BUDGET_TEMP:-}" ] && export APPTAINERENV_SNOWFL_SNIP_BUDGET_TEMP="$SNOWFL_SNIP_BUDGET_TEMP"
[ -n "${SNOWFL_SNIP_SCORE_ALLEXITS:-}" ] && export APPTAINERENV_SNOWFL_SNIP_SCORE_ALLEXITS="$SNOWFL_SNIP_SCORE_ALLEXITS"
[ -n "${SNOWFL_SNIP_NO_BN_RECAL:-}" ] && export APPTAINERENV_SNOWFL_SNIP_NO_BN_RECAL="$SNOWFL_SNIP_NO_BN_RECAL"
[ -n "${SNOWFL_SNIP_SALIENCY:-}" ] && export APPTAINERENV_SNOWFL_SNIP_SALIENCY="$SNOWFL_SNIP_SALIENCY"
[ -n "${SNOWFL_SNIP_BUDGET:-}" ] && export APPTAINERENV_SNOWFL_SNIP_BUDGET="$SNOWFL_SNIP_BUDGET"
[ -n "${SNOWFL_SNIP_BUDGET_TRUE:-}" ] && export SNOWFL_SNIP_BUDGET_TRUE APPTAINERENV_SNOWFL_SNIP_BUDGET_TRUE="$SNOWFL_SNIP_BUDGET_TRUE"
[ -n "${SNOWFL_SNIP_BUDGET_MINFRAC:-}" ] && export APPTAINERENV_SNOWFL_SNIP_BUDGET_MINFRAC="$SNOWFL_SNIP_BUDGET_MINFRAC"
[ -n "${SNOWFL_SNIP_BUDGET_PERFLOP:-}" ] && export APPTAINERENV_SNOWFL_SNIP_BUDGET_PERFLOP="$SNOWFL_SNIP_BUDGET_PERFLOP"
[ -n "${SNOWFL_SNIP_RANDOM_SELECT:-}" ] && export APPTAINERENV_SNOWFL_SNIP_RANDOM_SELECT="$SNOWFL_SNIP_RANDOM_SELECT"
[ -n "${SNOWFL_SNIP_STEM_PROTECT:-}" ] && export APPTAINERENV_SNOWFL_SNIP_STEM_PROTECT="$SNOWFL_SNIP_STEM_PROTECT"
[ -n "${SNOWFL_PERWIDTH_SBN:-}" ] && export APPTAINERENV_SNOWFL_PERWIDTH_SBN="$SNOWFL_PERWIDTH_SBN"
[ -n "${SNOWFL_PERWIDTH_SBN_NARROW:-}" ] && export APPTAINERENV_SNOWFL_PERWIDTH_SBN_NARROW="$SNOWFL_PERWIDTH_SBN_NARROW"
[ -n "${SNOWFL_EMA_MATURE_ROUNDS:-}" ] && export APPTAINERENV_SNOWFL_EMA_MATURE_ROUNDS="$SNOWFL_EMA_MATURE_ROUNDS"
[ -n "${SNOWFL_EMA_WARMUP_RND:-}" ] && export APPTAINERENV_SNOWFL_EMA_WARMUP_RND="$SNOWFL_EMA_WARMUP_RND"
[ -n "${SNOWFL_EMA_MATURE_AUTO:-}" ] && export APPTAINERENV_SNOWFL_EMA_MATURE_AUTO="$SNOWFL_EMA_MATURE_AUTO"
[ -n "${SNOWFL_OWEN_ROUTING_PROP:-}" ] && export APPTAINERENV_SNOWFL_OWEN_ROUTING_PROP="$SNOWFL_OWEN_ROUTING_PROP"
[ -n "${SNOWFL_EMA_SNIP_NO_UNDEF:-}" ] && export APPTAINERENV_SNOWFL_EMA_SNIP_NO_UNDEF="$SNOWFL_EMA_SNIP_NO_UNDEF"
[ -n "${SNOWFL_SERVER_EMA_SNIP:-}" ] && export APPTAINERENV_SNOWFL_SERVER_EMA_SNIP="$SNOWFL_SERVER_EMA_SNIP"
[ -n "${SNOWFL_OWEN_TIER_NORM:-}" ] && export APPTAINERENV_SNOWFL_OWEN_TIER_NORM="$SNOWFL_OWEN_TIER_NORM"
[ -n "${SNOWFL_OWEN_EXPLOIT_PEREXIT:-}" ] && export APPTAINERENV_SNOWFL_OWEN_EXPLOIT_PEREXIT="$SNOWFL_OWEN_EXPLOIT_PEREXIT"
[ -n "${SNOWFL_OWEN_VAL_UTIL:-}" ] && export APPTAINERENV_SNOWFL_OWEN_VAL_UTIL="$SNOWFL_OWEN_VAL_UTIL"
[ -n "${SNOWFL_OWEN_VU_FAST:-}" ] && export APPTAINERENV_SNOWFL_OWEN_VU_FAST="$SNOWFL_OWEN_VU_FAST"
[ -n "${SNOWFL_OWEN_VU_FAST_SAMPLES:-}" ] && export APPTAINERENV_SNOWFL_OWEN_VU_FAST_SAMPLES="$SNOWFL_OWEN_VU_FAST_SAMPLES"
[ -n "${SNOWFL_OWEN_DEADROUND_FREEZE:-}" ] && export APPTAINERENV_SNOWFL_OWEN_DEADROUND_FREEZE="$SNOWFL_OWEN_DEADROUND_FREEZE"
[ -n "${SNOWFL_OWEN_SIGNED_PHI:-}" ] && export APPTAINERENV_SNOWFL_OWEN_SIGNED_PHI="$SNOWFL_OWEN_SIGNED_PHI"
[ -n "${SNOWFL_OWEN_ANTICONF:-}" ] && export APPTAINERENV_SNOWFL_OWEN_ANTICONF="$SNOWFL_OWEN_ANTICONF"
[ -n "${SNOWFL_OWEN_UNIVERSAL:-}" ] && export APPTAINERENV_SNOWFL_OWEN_UNIVERSAL="$SNOWFL_OWEN_UNIVERSAL"
[ -n "${SNOWFL_OWEN_ADAPTIVE:-}" ] && export APPTAINERENV_SNOWFL_OWEN_ADAPTIVE="$SNOWFL_OWEN_ADAPTIVE"
[ -n "${SNOWFL_OWEN_ADAPT_KAPPA:-}" ] && export APPTAINERENV_SNOWFL_OWEN_ADAPT_KAPPA="$SNOWFL_OWEN_ADAPT_KAPPA"
[ -n "${SNOWFL_OWEN_ADAPT_EMA:-}" ] && export APPTAINERENV_SNOWFL_OWEN_ADAPT_EMA="$SNOWFL_OWEN_ADAPT_EMA"
[ -n "${SNOWFL_OWEN_VALTARGET:-}" ] && export APPTAINERENV_SNOWFL_OWEN_VALTARGET="$SNOWFL_OWEN_VALTARGET"
[ -n "${SNOWFL_OWEN_RESUME_GUARD:-}" ] && export APPTAINERENV_SNOWFL_OWEN_RESUME_GUARD="$SNOWFL_OWEN_RESUME_GUARD"
[ -n "${SNOWFL_SNIP_SCORE_QUANT:-}" ] && export APPTAINERENV_SNOWFL_SNIP_SCORE_QUANT="$SNOWFL_SNIP_SCORE_QUANT"
[ -n "${SNOWFL_SNIP_RESCORE_HYST:-}" ] && export APPTAINERENV_SNOWFL_SNIP_RESCORE_HYST="$SNOWFL_SNIP_RESCORE_HYST"
[ -n "${SNOWFL_REGROUP_RESUME_GUARD:-}" ] && export APPTAINERENV_SNOWFL_REGROUP_RESUME_GUARD="$SNOWFL_REGROUP_RESUME_GUARD"
[ -n "${SNOWFL_OWEN_RESUME_RESEED:-}" ] && export APPTAINERENV_SNOWFL_OWEN_RESUME_RESEED="$SNOWFL_OWEN_RESUME_RESEED"
[ -n "${SNOWFL_DETERMINISTIC:-}" ] && export APPTAINERENV_SNOWFL_DETERMINISTIC="$SNOWFL_DETERMINISTIC"
[ -n "${SNOWFL_SBN_INCLUDE_HEADS:-}" ] && export APPTAINERENV_SNOWFL_SBN_INCLUDE_HEADS="$SNOWFL_SBN_INCLUDE_HEADS"
[ -n "${SNOWFL_BN_DEEPEST_BATCHSTAT:-}" ] && export APPTAINERENV_SNOWFL_BN_DEEPEST_BATCHSTAT="$SNOWFL_BN_DEEPEST_BATCHSTAT"
[ -n "${SNOWFL_BN_MODE:-}" ] && export APPTAINERENV_SNOWFL_BN_MODE="$SNOWFL_BN_MODE"
[ -n "${SNOWFL_BN_CALIB_BATCHES:-}" ] && export APPTAINERENV_SNOWFL_BN_CALIB_BATCHES="$SNOWFL_BN_CALIB_BATCHES"
[ -n "${SNOWFL_EVAL_BS:-}" ] && export APPTAINERENV_SNOWFL_EVAL_BS="$SNOWFL_EVAL_BS"
export APPTAINERENV_SNOWFL_OWEN_NO_COMMON_MODE=1
export APPTAINERENV_SNOWFL_RAY_OBJSTORE_GB="${SNOWFL_RAY_OBJSTORE_GB:-6}"
export APPTAINERENV_SNOWFL_RAY_SPILL_DIR="${RD}/ray_spill"
[ -n "${SNOWFL_MEMPROBE:-}" ] && export APPTAINERENV_SNOWFL_MEMPROBE="$SNOWFL_MEMPROBE" APPTAINERENV_SNOWFL_MEMPROBE_EVERY="${SNOWFL_MEMPROBE_EVERY:-10}"
echo "[$(date '+%F %T')] ABL=${ABL} cell=${CELL} prune=${PRUNE} valclass=${VALCLASS} owenw=${OWENW} ema=${EMA} reg=${REG} nperm=${NPERM} sbn=${SBN} prefix=${PREFIX_ENV:-0} snipwarmup=${SNOWFL_SNIP_WARMUP:-0} saliency=${SNOWFL_SNIP_SALIENCY:-snip} budget=${SNOWFL_SNIP_BUDGET:-$([ "${SNOWFL_SNIP_GLOBAL_BUDGET:-0}" = 1 ] && echo perstage || echo uniform)} norm=${SNOWFL_SNIP_BUDGET_NORM:-1} use_target=${SNOWFL_USE_TARGET:-True} floor=${SNOWFL_FLOOR_SCALE:-0.0} honor_cli=${SNOWFL_OWEN_HONOR_CLI_REGROUP:-0} seed_loaders=${SNOWFL_SEED_LOADERS:-0} -> ${SAVE}"
SNOWFL_RUN_DIR="$RD" "${PYRUN[@]}" main.py $CFG $BASE "data.args.lda_alpha={${LDA}:100}" $VR_ARGS \
  $COMMON "app.args.pruning_mode=${PRUNE}" $BN $VAL "${EXTRAVAL[@]}" $FULLRESUME_ARGS $XARGS app.args.save_log_file="$SAVE"
_rc=$?
echo "[$(date '+%F %T')] ABL=${ABL} ${CELL} exit=${_rc} -> ${SAVE}"
exit ${_rc}
