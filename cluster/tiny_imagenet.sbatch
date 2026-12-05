#!/usr/bin/env bash
#SBATCH --job-name=tiny_imagenet
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=%x_%j.out
set -uo pipefail
cd "${SNOWFL_REPO:-$PWD}"
SCRATCH="${SNOWFL_SCRATCH:-$PWD}"
export TORCH_HOME=${SNOWFL_TORCH_HOME:-$SCRATCH/torch_cache} HF_HOME=${SNOWFL_HF_HOME:-$SCRATCH/hf_cache} SNOWFL_IMG_SIZE=224
_APPT="${SNOWFL_APPT:-apptainer}"
_SIF="${SNOWFL_SIF:-$PWD/snowfl.sif}"

M="${VMETHOD:?missing VMETHOD}"; VALPHA="${VALPHA:-0.1}"; SEED="${VSEED:-15}"
NR="${SNOWFL_NUM_ROUNDS:-100}"; CONC="${SNOWFL_VIT_CONC:-4}"
TAG="A${VALPHA}_S${SEED}_T${NR}${SNOWFL_TAGSFX:-}"
RD="${SNOWFL_VIT_RUNROOT:-$SCRATCH/vit_runs}/VIT_${M}_${TAG}"; mkdir -p "$RD/models"
SAVE="results_vit/${M^^}_VIT_${TAG}.pkl"
EXTRA_YAML=""

case "$M" in
  snowfl|snowfllite)  STRAT=src.server.strategies.SNOWFLFedAvg; CLI=src.apps.clients.SNOWFLClassificationClient; APP=src.apps.SNOWFLClassificationApp
    _NP=256; _RE=10; _MS=10; _WU=2; _EMA=0.5
    [ "$M" = snowfllite ] && { _NP=8; _RE=1; _MS=1; _WU=0; _EMA=0.0; }
    _NP="${SNOWFL_NPERM:-$_NP}"; _RE="${SNOWFL_REGROUP:-$_RE}"; _GAM="${SNOWFL_GAMMA:-0.99}"
    _EMA="${SNOWFL_EMA_DECAY:-$_EMA}"
    XA=( "app.args.width_scaling=[0.444,0.694,1.0,1.0]" "models.net.args.ee_layer_locations=[2,3,5,11]" "app.args.pruning_mode=['snip','snip','snip','none']" \
         app.args.training_loss=inclusive app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=0.05 app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular \
         app.args.send_full_local_state=False app.args.static_bn=True \
         server.strategy.args.bn_sync_every=0 server.strategy.args.bn_on_regroup=False server.strategy.args.runtime_owen_schedule=${SNOWFL_OWENSCHED:-False} \
         server.strategy.args.owen_clip_floor=${OWEN_FLOOR:-0.9} server.strategy.args.owen_clip_ceil=${OWEN_CEIL:-1.11} server.strategy.args.per_exit_floor_scale=${SNOWFL_FLOOR_SCALE:-0.0} server.strategy.args.owen_agg_warmup=${SNOWFL_OWENW:-9999} \
         server.strategy.args.owen_decouple_schedule=${SNOWFL_OWEN_DECOUPLE:-True} server.strategy.valuation.args.regroup_freeze_after=${SNOWFL_FREEZE:-0} \
         server.strategy.valuation.class=src.server.strategies.valuations.OwenMC server.strategy.valuation.args.model_name=net server.strategy.valuation.args.num_classes=200 \
         server.strategy.valuation.args.similarity=cosine server.strategy.valuation.args.aggressive_mode=False server.strategy.valuation.args.use_target_in_shapley=${SNOWFL_USE_TARGET:-True} \
         server.strategy.valuation.args.map_best_to_deepest=${SNOWFL_MAP_BEST:-False} server.strategy.valuation.args.strict_equal_groups=${SNOWFL_STRICT_EQ:-False} \
         server.strategy.valuation.args.gamma=${_GAM} server.strategy.valuation.args.temp0=${SNOWFL_OWEN_TEMP:-0.10} server.strategy.valuation.args.temp1=${SNOWFL_OWEN_TEMP:-0.10} server.strategy.valuation.args.beta0=1.8 server.strategy.valuation.args.beta1=2.2 \
         server.strategy.valuation.args.alpha=0.05 server.strategy.valuation.args.lam=0.02 server.strategy.valuation.args.additive_utility=False \
         server.strategy.valuation.args.ema_decay=${_EMA} server.strategy.valuation.args.regroup_every=${_RE} server.strategy.valuation.args.min_stay_rounds=${_MS} server.strategy.valuation.args.warmup_rounds=${_WU} server.strategy.valuation.args.n_perm=${_NP} ) ;;
  scalefl) STRAT=src.server.strategies.ScaleFLFedAvg; CLI=src.apps.clients.ReeFLClassificationClient; APP=src.apps.ScaleFLClassificationApp
    XA=( "app.args.width_scaling=[0.667,0.833,1.0,1.0]" "models.net.args.ee_layer_locations=[2,3,5,11]" "app.args.pruning_mode=['none','none','none','none']" \
         app.args.training_loss=inclusive app.args.send_full_local_state=True app.args.static_bn=True \
         app.client.args.kl_loss=forward app.client.args.kl_softmax_temp=3.0 app.client.args.kl_consistency_weight=0.05 app.client.args.kl_ramp_rounds=${NR} app.client.args.exit_weighting=triangular ) ;;
  fjord) STRAT=src.server.strategies.FjORDFedAvg; CLI=src.apps.clients.ScaleFLClassificationClient; APP=src.apps.ScaleFLClassificationApp
    XA=( "app.args.width_scaling=[0.324,0.478,0.694,1.0]" "models.net.args.ee_layer_locations=[11,11,11,11]" "app.args.pruning_mode=['scale','scale','scale','scale']" \
         app.args.training_loss=exclusive app.args.send_full_local_state=False app.args.static_bn=True server.strategy.args.fjord_structural=True ) ;;
  hetero) STRAT=src.server.strategies.HeteroFLFedAvg; CLI=src.apps.clients.ScaleFLClassificationClient; APP=src.apps.ScaleFLClassificationApp
    XA=( "app.args.width_scaling=[0.324,0.478,0.694,1.0]" "models.net.args.ee_layer_locations=[11,11,11,11]" "app.args.pruning_mode=['scale','scale','scale','scale']" \
         app.args.training_loss=exclusive app.args.send_full_local_state=True app.args.static_bn=True ) ;;
  darkdistill) STRAT=src.server.strategies.darkdistill_fedavg.DarkDistillFedAvg; CLI=src.apps.clients.darkdistill_classification_client.DarkDistillClassificationClient; APP=src.apps.darkdistill_classification_app.DarkDistillClassificationApp
    XA=( "app.args.width_scaling=[0.827,1.0,1.0,1.0]" "models.net.args.ee_layer_locations=[1,2,5,11]" "app.args.pruning_mode=['scale','none','none','none']" \
         app.args.training_loss=depthfl app.args.static_bn=True server.strategy.args.darkdistill.backbone=vit ) ;;
  reefl) STRAT=src.server.strategies.ReeFLFedAvg; CLI=src.apps.clients.ReeFLClassificationClient; APP=src.apps.ReeFLClassificationApp
    EXTRA_YAML="configs/reeFL/dataset/tiny_imagenet.yaml"
    XA=( "app.args.width_scaling=[1.0,1.0,1.0,1.0]" "models.net.args.ee_layer_locations=[1,2,5,11]" "app.args.pruning_mode=['scale','scale','scale','scale']" \
         app.args.training_loss=inclusive app.args.static_bn=True app.client.args.kl_loss=dynamic_ma app.client.args.kl_consistency_weight=1.0 app.client.args.kl_softmax_temp=1.0 app.client.args.kl_ramp_rounds=${NR} \
         models.net.args.freeze_base_model=${REEFL_FREEZE:-True} )
    [ -n "${REEFL_ADAPTER:-}" ] && XA+=( "models.net.args.adapter={'name':'${REEFL_ADAPTER}','args':{}}" )
    echo "[REEFL-CFG] freeze_base_model=${REEFL_FREEZE:-True} adapter=${REEFL_ADAPTER:-null}" ;;
  depthfl) STRAT=src.server.strategies.EarlyExitFedAvgSC; CLI=src.apps.clients.ReeFLClassificationClient; APP=src.apps.ScaleFLClassificationApp
    XA=( "app.args.width_scaling=[0.827,1.0,1.0,1.0]" "models.net.args.ee_layer_locations=[1,2,5,11]" "app.args.pruning_mode=['scale','depth','depth','depth']" \
         app.args.training_loss=inclusive app.args.static_bn=True app.client.args.kl_loss=all app.client.args.kl_softmax_temp=1.0 app.client.args.kl_consistency_weight=1.0 app.client.args.kl_ramp_rounds=${NR} ) ;;
  inclusivefl) STRAT=src.server.strategies.InclusiveFL; CLI=src.apps.clients.ReeFLClassificationClient; APP=src.apps.InclusiveFLClassificationApp
    XA=( "app.args.width_scaling=[0.827,1.0,1.0,1.0]" "models.net.args.ee_layer_locations=[1,2,5,11]" "app.args.pruning_mode=['scale','scale','scale','scale']" \
         app.args.training_loss=inclusivefl app.args.static_bn=True ) ;;
  *) echo "[FAIL] unknown VMETHOD=$M"; exit 1 ;;
esac

_LNRECAL="${SNOWFL_VIT_LN_RECAL:-0}"; _VITSNIP=0; case "$M" in snowfl|snowfllite) _VITSNIP=1 ;; esac
_PTLN=off; case "$M" in snowfl|snowfllite) _PTLN="${SNOWFL_VIT_PERTIER_LN:-off}" ;; esac
_OWENENV=()
case "$M" in
  snowfl|snowfllite)
    _OWENENV=( --env SNOWFL_OWEN_SELECT="${SNOWFL_OWEN_SELECT:-1}"
               --env SNOWFL_OWEN_REASSIGN="${SNOWFL_OWEN_REASSIGN:-1}"
               --env SNOWFL_DEEP_COVER_MIN="${SNOWFL_DEEP_COVER_MIN:-2}"
               --env SNOWFL_OWEN_UCB_C="${SNOWFL_OWEN_UCB_C:-0.10}"
               --env SNOWFL_OWEN_AGE_CAP="${SNOWFL_OWEN_AGE_CAP:-25}"
               --env SNOWFL_OWEN_HONOR_CLI_REGROUP="${SNOWFL_OWEN_HONOR_CLI_REGROUP:-1}" ) ;;
esac
echo "[OWEN-ENV] m=$M -> ${_OWENENV[*]:-<none: baseline>}"
echo "[OWEN-CLI] agg_warmup=${SNOWFL_OWENW:-9999} floor_scale=${SNOWFL_FLOOR_SCALE:-0.0} use_target=${SNOWFL_USE_TARGET:-True} map_best=${SNOWFL_MAP_BEST:-False} strict_eq=${SNOWFL_STRICT_EQ:-False} clip=[${OWEN_FLOOR:-0.9},${OWEN_CEIL:-1.11}] sched=${SNOWFL_OWENSCHED:-False} deep_cover=${SNOWFL_DEEP_COVER_MIN:-2}"
_FRENV=(); [ -n "${SNOWFL_FULL_RESUME:-}" ] && _FRENV=(--env SNOWFL_FULL_RESUME="$SNOWFL_FULL_RESUME")
PYRUN=("$_APPT" exec --nv --env TORCH_HOME=$TORCH_HOME --env HF_HOME=$HF_HOME --env SNOWFL_IMG_SIZE=224 \
  --env SNOWFL_VIT_LN_RECAL=$_LNRECAL --env SNOWFL_VIT_SNIP=$_VITSNIP --env SNOWFL_RUN_DIR=$RD \
  --env SNOWFL_VIT_PERTIER_LN=$_PTLN \
  "${_OWENENV[@]}" "${_FRENV[@]}" \
  --bind "${SNOWFL_BIND:-$PWD}" "$_SIF" python3.8)
echo "[$(date '+%F %T')] TINY-IMAGENET m=$M alpha=$VALPHA seed=$SEED conc=$CONC SNIP=$_VITSNIP LN=$_LNRECAL PTLN=$_PTLN -> $SAVE"
SNOWFL_RUN_DIR="$RD" "${PYRUN[@]}" main.py tiny_imagenet.yaml ${EXTRA_YAML} \
  app.run.num_rounds=${NR} app.run.test_every_n=${SNOWFL_TEST_EVERY:-5} app.run.save_every_n=10 \
  "data.args.lda_alpha={${VALPHA}:100}" data.args.reset=False data.args.augment_mode=strong vram=8000 \
  server.strategy.args.min_fit_clients=10 simulation.num_clients=100 simulation.max_concurrent_clients=${CONC} \
  wandb_args.mode=disabled seed=${SEED} \
  models.net.args.no_of_exits=4 models.net.args.img_size=224 models.net.args.patch_size=16 models.net.args.pretrained=True \
  server.strategy.class=$STRAT app.client.class=$CLI app.class=$APP \
  "${XA[@]}" \
  app.args.save_log_file="$SAVE"
echo "[$(date '+%F %T')] TINY-IMAGENET $M done rc=$? -> $SAVE"
