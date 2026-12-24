# Epsilon and v-prediction checkpoints

Prediction type tells the sampler how to interpret the UNet output. It does not
change the UNet architecture or require a different QNN conversion. A converted
model can load and execute with the wrong type while producing broken images,
which is why the package must carry the setting to the runtime.

## Detection and override

NPuForge reads three places of the safetensors header, in this order
(`CheckpointInfo.PredictionType.detect` in the app, `detect_prediction` in the
PC kit):

1. `modelspec.prediction_type` in the `__metadata__` object. The
   [Stability AI ModelSpec 1.0.1 specification](https://github.com/Stability-AI/ModelSpec)
   defines `v` and `epsilon`; NPuForge also recognises `v_prediction` and
   `v-prediction`, which are common scheduler/config spellings. kohya's
   sd-scripts write this field.
2. `modelspec.predict_key` in `__metadata__`, with the same values. ComfyUI's
   checkpoint save writes this field instead of the first.
3. A tensor named `v_pred` among the weights. ComfyUI writes this empty tensor
   when it saves a v-prediction model, and its SDXL loader recognises a
   v-prediction checkpoint by it alone.

The fields are optional and community metadata is not always reliable.
Therefore:

- what the checkpoint says selects the initial UI value, and the note under
  the choice says whether it came from metadata or from the `v_pred` tensor;
- the user can override either value before conversion;
- a recognised field comes before the tensor, and a field with an unrecognised
  value is skipped;
- a checkpoint that says nothing defaults to epsilon, matching every export
  before version 1.0.8;
- prediction type never follows the QAIRT/QNN version.

The conversion report records whether the selected value came from an explicit
choice, checkpoint metadata, the `v_pred` tensor or the compatibility default.

⚠ Places 2 and 3 were added on 2026-12-24. Until then only the first field was
read, and NoobAI-XL V-Pred 1.0 has none of the fields: its header holds
`__metadata__` = `{current_epoch, global_step}` and the empty tensors `v_pred`
and `ztsnr`. It converted as epsilon, which gives broken images (see the top
of this page), unless the user changed the choice by hand. The `ztsnr` tensor (zero terminal SNR, a sampler
setting) is not carried into the export: the package contract below has the
prediction type only.

## Export and runtime contract

For v-prediction, the exported ZIP contains an empty root entry named `V_PRED`.
For epsilon prediction, that entry is absent. LocalDream checks this marker and
passes `--use_v_pred` to its native backend. Nightmare Mobile 1.6.075 implements
the same package contract, so one converted ZIP works in both runtimes without
manual editing.

The marker affects scheduler-side interpretation only. The QNN graph, weight
conversion, calibration and compilation paths are identical for both prediction
types.
