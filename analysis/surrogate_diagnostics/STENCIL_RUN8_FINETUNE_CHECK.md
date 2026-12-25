# Does the NN learn from one new Finesse result?

This check follows the NN before and after each training pass in round 1. It compares the best known point with the selected upper-edge point, using their actual saved Finesse results.

**Replay check.** The kept model's weights exactly match the saved run8 round-1 weights. Maximum weight difference: 0; maximum saved-history difference: 0.

## What the saved results show

- Finesse says the selected upper-edge point is worse by 6.42326e-05 (2.60% higher cost).
- The version kept by the original rule still ranks the two points incorrectly.
- None of the inspected versions puts these two points in the correct cost order.
- Pass 16 gives the closest costs at both examined points, but closer costs alone do not guarantee the correct order.
- At the best known point, absolute cost error falls: 0.01064314 before training → 0.009877704 in the kept version.
- At the selected upper-edge point, absolute cost error rises: 0.002248778 before training → 0.002333909 in the kept version.
- At the selected point, the larger contribution error in the kept version is the perturbation contribution (0.002310716). Signed errors in the two contributions can offset each other.
- At both points, errors in the small power changes caused by ROC perturbations account for at least 99.0% of the combined error in the two cost contributions. Learning those small changes accurately is the main weakness shown by this check.
- Allowing the code to keep the starting NN would not change this round's choice: the kept version scores better on the existing validation check.
- The kept version has the lowest original validation score among the versions eligible to be kept.

| Point | Actual Finesse cost | NN cost before training | NN cost in kept version | Cost error before | Cost error in kept version |
|----|----|----|----|----|----|
| Best known point | 0.002473963 | 0.0131171 | 0.01235167 | 0.01064314 | 0.009877704 |
| Selected upper-edge point | 0.002538195 | 0.004786973 | 0.004872104 | 0.002248778 | 0.002333909 |

## Follow the predictions during training

![cost history](report_assets/STENCIL_RUN8_FINETUNE_CHECK-1.png)

Dashed lines are the actual Finesse costs. Solid lines are NN predictions with dropout disabled. The vertical dotted line marks the version kept by the original rule. Being close to Finesse matters; the lower of the two NN curves shows which of these points the NN would prefer.

![cost parts](report_assets/STENCIL_RUN8_FINETUNE_CHECK-2.png)

Total cost is the sum of these two contributions. The nominal-power contribution is 0.5 divided by nominal power. The perturbation contribution is 0.5 times the sum of the four absolute power changes, each divided by its ROC step. Separating them shows which part causes the cost error.

![selection check](report_assets/STENCIL_RUN8_FINETUNE_CHECK-3.png)

The top panel is the original power/response validation score; the middle panel measures cost accuracy at these two points. They have different units and cannot be compared numerically. The last panel asks only which of the two points the NN considers better. This is not a test of the whole search region.

![local cost maps](report_assets/STENCIL_RUN8_FINETUNE_CHECK-4.png)

All panels use the same color scale. The star marks the best known point and the circle the selected point. These saved Finesse grid values have already been examined, so they are development evidence, not an independent final test. No new Finesse calculations were made for these maps.

## How to interpret this check

The NN learned some of the new Finesse information, but its predictions of the small power changes remained too inaccurate to choose correctly between these two points. The cost depends strongly on those changes. Keeping a different training pass alone does not fix the wrong order in this round.

If the two point predictions become accurate but the original rule keeps a less accurate version, version selection deserves attention. If none of the versions predicts their costs accurately, simply keeping a different version cannot solve that error: the training itself needs investigation. Good predictions at these two points also do not establish good predictions between them.

The original rule can keep only passes 1, 5, 10, 15, 20. It chooses using the original validation score, which measures nominal-power and power-change errors rather than central cost ranking. Pass 0 is the incoming NN and is plotted for comparison; the original rule does not consider keeping it.

This is one round, so it cannot establish how every feedback round behaves or prove that a proposed training change will improve PSO. The check uses 81 training designs and 15 validation designs, including 1 newly selected design. No new Finesse calculations or PSO search were run. Source-file hashes were checked after the replay; the original model and data files are unchanged.

## Saved evidence

The original evidence files are `outputs/stencil_run8_finetune_check/evidence.json` and `epoch_check.csv`. The training passes, settings and source hashes are reproduced below.

### All inspected training passes

| Pass | Eligible to be kept | Original validation score | Selected-point cost error | Best-point cost error | Cost order |
|----|----|----|----|----|----|
| 0 | No | 0.4159168 | 0.002248778 | 0.01064314 | Wrong |
| 1 | Yes | 0.3669906 | 0.002374611 | 0.01063509 | Wrong |
| 2 | No | 0.3635431 | 0.003483434 | 0.01163683 | Wrong |
| 3 | No | 0.3681465 | 0.003340073 | 0.01143334 | Wrong |
| 4 | No | 0.3764988 | 0.002916812 | 0.01088264 | Wrong |
| 5 | Yes | 0.3606717 | 0.002333909 | 0.009877704 | Wrong |
| 6 | No | 0.4079209 | 0.002357769 | 0.01003075 | Wrong |
| 7 | No | 0.4638225 | 0.00263603 | 0.01037524 | Wrong |
| 8 | No | 0.4266204 | 0.002776665 | 0.00909674 | Wrong |
| 9 | No | 0.6995872 | 0.002413222 | 0.008101121 | Wrong |
| 10 | Yes | 0.6618964 | 0.002612839 | 0.007889893 | Wrong |
| 11 | No | 0.5409859 | 0.003080273 | 0.008422536 | Wrong |
| 12 | No | 0.3892529 | 0.005101405 | 0.009373552 | Wrong |
| 13 | No | 0.408927 | 0.004323016 | 0.008571368 | Wrong |
| 14 | No | 0.4406886 | 0.003358127 | 0.008022052 | Wrong |
| 15 | Yes | 0.4789695 | 0.001551464 | 0.00794972 | Wrong |
| 16 | No | 0.5625202 | 0.0009672199 | 0.007712113 | Wrong |
| 17 | No | 0.6208923 | 0.001601235 | 0.007862044 | Wrong |
| 18 | No | 0.4468896 | 0.001630745 | 0.009985418 | Wrong |
| 19 | No | 0.4605723 | 0.002443712 | 0.01079455 | Wrong |
| 20 | Yes | 0.4484689 | 0.00282746 | 0.01119359 | Wrong |

### Training settings

Device: cuda:0.

```json
{
  "batch_size": 32,
  "cavity_length_m": 3994.47,
  "checkpoint_selection": "nominal_delta_loss",
  "delta_scale_multiplier": 0.1,
  "learning_rate": 0.0001,
  "loss": {
    "center_error_scale": 0.001,
    "center_power": 282.09,
    "center_weight": 10.0,
    "center_width": 0.01,
    "delta_scale_floor_w": 1.0,
    "delta_weight": 10.0,
    "mode": "center_focused",
    "supervision": "nominal_delta"
  },
  "n_epochs": 20,
  "print_interval": 5,
  "reference_checkpoint": "MLP/stencil/models/run2/base_500_stencil.pt",
  "save_loss_interval": 5,
  "stability_policy": "all_five",
  "supplemental_training_data": "MLP/stencil/data/run8/initial_extra_train_85.h5",
  "weight_decay": 0.0001
}
```

### Source files and SHA-256 hashes

| Source file | SHA-256 |
|----|----|
| `MLP/stencil/checkpoint.py` | `6b31a920264e95b5702d0f7e2ca523dd5e8922c7f7b4d047299b7c83c374b80e` |
| `MLP/stencil/data/run8/README.md` | `103976198171835671c32ae23056fda1820847e2a60c3f2dd2c0b1f1463e5e47` |
| `MLP/stencil/data/run8/acquisition/initial_state.json` | `5e707c0e0fcb736f572358d305265673fa326fa49c2c926129c3c3a2f111ab2e` |
| `MLP/stencil/data/run8/acquisition/round1.json` | `f96f752d59d6f94cc6850699b98113509482321bebe7a81209d98208fe321eb4` |
| `MLP/stencil/data/run8/acquisition/round10.json` | `3c0a06b58d16f5725c048ba44e89aa538095507322eb4e4204bea3cb58244797` |
| `MLP/stencil/data/run8/acquisition/round10_selected.json` | `7597ee53ac0c2c4a6c74f3c82045165956bad12eb40430f83295ab68f95ae053` |
| `MLP/stencil/data/run8/acquisition/round10_selected.npz` | `ba2b52e0295a45ee677e926a8eed1813dbd21e9f78fe67de00306a78059537f9` |
| `MLP/stencil/data/run8/acquisition/round11.json` | `24e78819e8ab883d53dddf064bb4c0fc1f189ec7d045d235e36e540a3414a2cb` |
| `MLP/stencil/data/run8/acquisition/round11_selected.json` | `c0c8f88ea1dd690e17e2b718ecafd13382339e7f543cea9831a4dce8d44e9039` |
| `MLP/stencil/data/run8/acquisition/round11_selected.npz` | `d230622876943a7e88729a5c1e0e777d627002f4edde0307cd9c1a56f38898be` |
| `MLP/stencil/data/run8/acquisition/round12.json` | `54cedfeeb686fa2bf29ff635bb2f4adc0bfc628d0a639663a4bec6c1984ff73a` |
| `MLP/stencil/data/run8/acquisition/round12_selected.json` | `1f5d3154547e77243e3bd9cfda3bf33cd1abd17f9c4e74c8ea33ad7051864881` |
| `MLP/stencil/data/run8/acquisition/round12_selected.npz` | `371af0e5bc3f3ef0c545d27c18b6a0918b2f35be49e17e0b48918f3afb54b817` |
| `MLP/stencil/data/run8/acquisition/round13.json` | `955fc181856ff84170d4969993540df6bbf7c558ad23b2bacff4ef062a278d44` |
| `MLP/stencil/data/run8/acquisition/round13_selected.json` | `790163a531d8318d47afe04a1456d82187a801a6b5701e47d5f2a7be97411243` |
| `MLP/stencil/data/run8/acquisition/round13_selected.npz` | `bde328eeb7220b5816f0d3dac41989652271c0c396d24fcf422c34750f21c847` |
| `MLP/stencil/data/run8/acquisition/round14.json` | `9b0dcd76f1709d2baf766b7cbe480073db105b5684237b11790a94de0eb2df96` |
| `MLP/stencil/data/run8/acquisition/round14_selected.json` | `b5b933117543bce7a0c589d82ff85cb97e8bc1e3234ffb6790ee44bb8fccbd0a` |
| `MLP/stencil/data/run8/acquisition/round14_selected.npz` | `4665bdfea34e24bdde1bc7542b03a8e41b2fcfb9f0071de757bf9f230f10f4ae` |
| `MLP/stencil/data/run8/acquisition/round15.json` | `7c741474556a42e39a806a3d29681dd3a9f3c741167e6f41f12e29f03eccdee8` |
| `MLP/stencil/data/run8/acquisition/round15_selected.json` | `308b553fed8ec2516cf6c0490b5eda8bca8f9fb514aa9c21e8826e97c0493dd9` |
| `MLP/stencil/data/run8/acquisition/round15_selected.npz` | `6109cef9d1103f28c6c0b2487f48f83717337a96e274a438a3f4aa21adaeecd6` |
| `MLP/stencil/data/run8/acquisition/round16.json` | `a1e1e7679664029225c269451b5646f915f064fec86c23d8ffdc53a2cbb31840` |
| `MLP/stencil/data/run8/acquisition/round16_selected.json` | `30dcf1b882839d5f85832ee0378637f9f844c22f07b61d4a7648c6eebf455e7e` |
| `MLP/stencil/data/run8/acquisition/round16_selected.npz` | `807b5196cdf4a0ac5776bb3b9c760763e0ac391b4ee0fdf74b2b9889973d3f70` |
| `MLP/stencil/data/run8/acquisition/round17.json` | `14b2280cf3d5c739ef1e0a3b13a72240a7591e3c707eb7f15c3c0b61f2d341a7` |
| `MLP/stencil/data/run8/acquisition/round17_selected.json` | `104b0c1e72fa835af9843172a458a82be55cd5c95dd8049a2c5e4ce428ea9500` |
| `MLP/stencil/data/run8/acquisition/round17_selected.npz` | `8e984aeadfe5a6859f3a77dc31318993fe9d9d41a1f269bcb3137ca64fbe1839` |
| `MLP/stencil/data/run8/acquisition/round18.json` | `8a171df0b4e4af13f99acc7606883d60b5c75e4915f4bd70295be695e6091447` |
| `MLP/stencil/data/run8/acquisition/round18_selected.json` | `97856df737842fcbc3452f6c9565e30a802253d475aba8b89246bafff75066b5` |
| `MLP/stencil/data/run8/acquisition/round18_selected.npz` | `66f289a36005f3ec4c8c64fbd16dd6f288873c8607bd224fe6487693a9b04a7a` |
| `MLP/stencil/data/run8/acquisition/round19.json` | `d72dd00d1a085dfc477c18a29ba244388c49874ad38dcfa7f9c29c766f91b1f0` |
| `MLP/stencil/data/run8/acquisition/round19_selected.json` | `6729535f22c96bd3014c3392a9d256306949dce303ec324759775f39e8f40619` |
| `MLP/stencil/data/run8/acquisition/round19_selected.npz` | `cbb8695ea79a26cb5681125d240e2aee3f44c927b0a7d8b7c2747e157c297c84` |
| `MLP/stencil/data/run8/acquisition/round1_selected.json` | `30894b4bd32bfaa6fd872875b028b2adf5850036a332aaa419a8a2cfa5b49e12` |
| `MLP/stencil/data/run8/acquisition/round1_selected.npz` | `bdf11f39fd91bb234b345328063040ef83adea46e07ba9e0676f8adc7ebf710a` |
| `MLP/stencil/data/run8/acquisition/round2.json` | `22e96a4a1a61654b761c4bd4b2ddac8617fe24d5b3280a7f07cf309d7a46300d` |
| `MLP/stencil/data/run8/acquisition/round20.json` | `821b4529d536cb49daa8f2fa8c0ada4c7d36e79ef7d10cafc23c9dc3fb637c84` |
| `MLP/stencil/data/run8/acquisition/round20_selected.json` | `2f4309dceb13f58a4ca62846cda125ddaa4307d80b35aae7b9069043dd54d4ef` |
| `MLP/stencil/data/run8/acquisition/round20_selected.npz` | `34db0c382da49fad5eb5e95ac875c149b5f893d6500e297a6a0fd685c7670979` |
| `MLP/stencil/data/run8/acquisition/round21.json` | `cd27e89c75ee4dde250e8967dedbfd1402e5555670bcb3c797fe8c6968d2bc1c` |
| `MLP/stencil/data/run8/acquisition/round21_selected.json` | `4116b0478eb8a90c3b39f07e8b6dac13e313fe9167bcd563ff7893238651eaa7` |
| `MLP/stencil/data/run8/acquisition/round21_selected.npz` | `59968e37b238efa98c84a5f2ab71d4c06a042ddd6aad7c4046eb15af49bb9492` |
| `MLP/stencil/data/run8/acquisition/round22.json` | `5ebc0b3b601ef919636c51545fbd49fa64d3578e059401630c9537cb4dd96c5e` |
| `MLP/stencil/data/run8/acquisition/round22_selected.json` | `203361196f24ae83a079279dbe02196b90f42c00f4117ac2dee29f225c0cbbbd` |
| `MLP/stencil/data/run8/acquisition/round22_selected.npz` | `3b596659b83944f33ea9cc067e4d5e0f85df06b273cc07b5c7c99bc2c8f7d114` |
| `MLP/stencil/data/run8/acquisition/round23.json` | `17ef9cd5b49863d327011421d24e6cbd37c0092b8bcc2f7e4e3b04815ec30270` |
| `MLP/stencil/data/run8/acquisition/round23_selected.json` | `3e5e56e73e4636d874dcece3835643298d5ef467168ae4c5248f30da53f09e6b` |
| `MLP/stencil/data/run8/acquisition/round23_selected.npz` | `c52b889490d7df99de8dd945a72e8b0f63c4536d6ae15aff7139ee8c44bd9ecd` |
| `MLP/stencil/data/run8/acquisition/round24.json` | `62831eaea0be6e07dbb824bad1cf943b8af1a0f598a58677c4bfce922ad7428d` |
| `MLP/stencil/data/run8/acquisition/round24_selected.json` | `f62b043c4ec98ea26686455a9fe835f65a7900842bad52a3df8d7a8fbb6338cd` |
| `MLP/stencil/data/run8/acquisition/round24_selected.npz` | `253188b7f4362ac87c37281daf72f403b0d04e71ebe147da73834ae1e63707ba` |
| `MLP/stencil/data/run8/acquisition/round25.json` | `d6e86470865d4002b2cb30925062cdbe492ba367de25b40899049b872d769d9f` |
| `MLP/stencil/data/run8/acquisition/round25_selected.json` | `a033200aa3784a85f2dfa01e2b974a726a7b6bfaf7400488871bf792a752a95c` |
| `MLP/stencil/data/run8/acquisition/round25_selected.npz` | `08d559fab88f4d9719e73a6d02190051c415e6b9309c812a13e3380c9231d738` |
| `MLP/stencil/data/run8/acquisition/round26.json` | `4acd664ec43d4207e72a55872be2fbc702db99ac8ae9ae2717c8cafc8731a063` |
| `MLP/stencil/data/run8/acquisition/round26_selected.json` | `9419746a4ad7e0126714f8fa97d8fec1eff64187954f7e8a875a9dda3b9c9582` |
| `MLP/stencil/data/run8/acquisition/round26_selected.npz` | `7f44b79e59e03ff353a2761baca40adfdbe7793591818741b1d36d13730db373` |
| `MLP/stencil/data/run8/acquisition/round27.json` | `957decb2f707c5e34ea63ed30dc5e16b993b683cf92a3d7e97efdec56643579d` |
| `MLP/stencil/data/run8/acquisition/round27_selected.json` | `eb3b914b6e895421cfc7db6e23443aee3816a03b7b3c181fd9e7ce1a57d722ea` |
| `MLP/stencil/data/run8/acquisition/round27_selected.npz` | `d2f5ad9299a1f8152715ff7ba1842a2fe66e2e12cc43c447d8b0749c6a4ef820` |
| `MLP/stencil/data/run8/acquisition/round28.json` | `23a530344e28ecf35a2fca2db29b363b80421e64c45b40db603a3a9e6a369aaf` |
| `MLP/stencil/data/run8/acquisition/round28_selected.json` | `34b70e43b181406746770c137e10a3440056be7fb28a54a06f9e8f6fa5b26837` |
| `MLP/stencil/data/run8/acquisition/round28_selected.npz` | `86b10bcb06df94f3a0e744850ec7578a544014e670393e0416312bd3380f62a0` |
| `MLP/stencil/data/run8/acquisition/round29.json` | `2e03214c36a97c06d52428d40674fcd971920ce506cce87eadac075181611eac` |
| `MLP/stencil/data/run8/acquisition/round29_selected.json` | `4ea50e807aea1a7effcbf546f52df4c510d8c25f22102b9cdca81bd30ecf5a90` |
| `MLP/stencil/data/run8/acquisition/round29_selected.npz` | `4b0e56f3ed3db215aa41413e5a5ce0565ea2a75eafcdb65d3c28ef4376291737` |
| `MLP/stencil/data/run8/acquisition/round2_selected.json` | `960ceedb93606f040b81aba85391535905d687df0b48505fcfa526815ad4cef5` |
| `MLP/stencil/data/run8/acquisition/round2_selected.npz` | `5504dc7186ff002f5bcd99efe02b659c7a104e72bd197f3af91f5551b2337651` |
| `MLP/stencil/data/run8/acquisition/round3.json` | `900d28d78eaad64f306d5a2848bbc67d39a72e0f89071eb41e82c9904a0e1cf6` |
| `MLP/stencil/data/run8/acquisition/round30.json` | `9ccbda1f0a8a2290f1495dc08830d3111ca389516606537ee1d9c6fe55ba9c56` |
| `MLP/stencil/data/run8/acquisition/round30_selected.json` | `c49d8afa685349865313254b57a9333882932e83c52e25150329e5c895b77120` |
| `MLP/stencil/data/run8/acquisition/round30_selected.npz` | `0d1a138cf2536fb5b98eca2176617e3f01cf450d0ff90b044a4508e1e5398843` |
| `MLP/stencil/data/run8/acquisition/round31.json` | `77e89e88fa6f8371f9691c6bf8038719c3e619861d37b8d083eddb5dc7177994` |
| `MLP/stencil/data/run8/acquisition/round31_selected.json` | `d0c1261da4948eb35f91a43ac0a81636e283d0b8633595a514ad8c7b6dd376f0` |
| `MLP/stencil/data/run8/acquisition/round31_selected.npz` | `f084dd0d08db89fe2e5a3a665912f3b0bc96c9d6fa28cc20d2303984156848e2` |
| `MLP/stencil/data/run8/acquisition/round32.json` | `6230cc8f449fd88a29232435e38e14f03d551b7c95fa1d470f12f71cf58c4266` |
| `MLP/stencil/data/run8/acquisition/round32_selected.json` | `95c572d4c384a1993467453e189642ebe0cad80e29a9538ac0e9dc782b4a2c5e` |
| `MLP/stencil/data/run8/acquisition/round32_selected.npz` | `3d988a2e0570313aadebb364c2ca83132dc39f3fd6fa91722ef36e448e7889b4` |
| `MLP/stencil/data/run8/acquisition/round33.json` | `24debd673822eae85e0f919c94adff3d091b51701964d0565d29c624d5ff7238` |
| `MLP/stencil/data/run8/acquisition/round33_selected.json` | `173bbd58202acf5a4353c29b638845613f303b3e60dda14aace7bc2d4fcc8845` |
| `MLP/stencil/data/run8/acquisition/round33_selected.npz` | `05b739b93df5d435125537875f41a8caac5da012ff180441713bd45e48d14fd5` |
| `MLP/stencil/data/run8/acquisition/round34.json` | `36a30e49ff14ac6b4ab653821409a380f9d9f7c3e2b95b4dc4753e89d1ac1d7a` |
| `MLP/stencil/data/run8/acquisition/round34_selected.json` | `2584018ceace80d6b64d81c4c9932bd7696d890f34d83e8ede0768546bc67a3b` |
| `MLP/stencil/data/run8/acquisition/round34_selected.npz` | `ffc450eec89183f4281417f792e4f80a4821130dd3fba7975ccaa485586f8552` |
| `MLP/stencil/data/run8/acquisition/round35.json` | `d70b2eda441c715e8983fc3208cb4488c13f8f4292b4a3655ab089a3348ec959` |
| `MLP/stencil/data/run8/acquisition/round35_selected.json` | `7cb7902892b0608a3cf37297cf4871ef64ccee7b706987c0369d30a65257f279` |
| `MLP/stencil/data/run8/acquisition/round35_selected.npz` | `85d412e540a2e3dd1e3ad0d45d66767523d138567033b343fe90f383cc8ba926` |
| `MLP/stencil/data/run8/acquisition/round36.json` | `7740eee57372f3e84e73dc54128ab15efefae020a903a4d3cd0e8993087eec4c` |
| `MLP/stencil/data/run8/acquisition/round36_selected.json` | `d7942697ef5eeae2da0e89d275ef1f50e75a64d5218d8c4408e2da788c3ea507` |
| `MLP/stencil/data/run8/acquisition/round36_selected.npz` | `f4e9d6b21347d4f420f6d69abfac41221481beb2733745f2995abc805917e8b6` |
| `MLP/stencil/data/run8/acquisition/round37.json` | `e0ee25677fd4bf02b58d007402eebe85d89d6ce5a05584d6cb5ea1e4ca2a5991` |
| `MLP/stencil/data/run8/acquisition/round37_selected.json` | `bcf9d69be913455a475d74bfa21dd125f65f9d735b52eea0d088de1063115777` |
| `MLP/stencil/data/run8/acquisition/round37_selected.npz` | `3c62911043af95c339366dd5e97bd2e88658b4cc960f01906456133f3ecd3259` |
| `MLP/stencil/data/run8/acquisition/round38.json` | `041d75341b6dacd8043a78d2afc005080e102beb6a4db499f21fdefcc5fcfa2b` |
| `MLP/stencil/data/run8/acquisition/round38_selected.json` | `65e34a55bb16b894cf3aececfbecd50dbb75bce00b50ff087a9422802965f425` |
| `MLP/stencil/data/run8/acquisition/round38_selected.npz` | `a23143ac2743002caae47558c0cb0b9d1a6b997ac1fe3ad25c3a3ecbbeb5f31d` |
| `MLP/stencil/data/run8/acquisition/round39.json` | `016741d9dfc91b0b35fbc0a033f5cc32f36f772a0b3491391d953c9b5c5234d0` |
| `MLP/stencil/data/run8/acquisition/round39_selected.json` | `2eb5719e7a5ca58d5844accd22c6374da7d2cf7d5b2bd1c1c33cffd4e5585d59` |
| `MLP/stencil/data/run8/acquisition/round39_selected.npz` | `b6086d1bef3c81475bd993c4c470f21e8e29a0323ba4874252115198d3776efe` |
| `MLP/stencil/data/run8/acquisition/round3_selected.json` | `58059d919c34fa4afa2fbed3479a76b1c7090c0af7384a17de52baa9c62ddafc` |
| `MLP/stencil/data/run8/acquisition/round3_selected.npz` | `4557589809b2b92e3290239c9fed5b1f77b71d54ddff072db2dc18f92cc37293` |
| `MLP/stencil/data/run8/acquisition/round4.json` | `34553116a149562776413dc570e0c68608aad502ef079adc0facc385133bba49` |
| `MLP/stencil/data/run8/acquisition/round40.json` | `ae6df5c146b1184f43c89bec11727619958d5e31f66e137c564007101e11e78c` |
| `MLP/stencil/data/run8/acquisition/round40_selected.json` | `4f9da8294d48152e572a0f432874f8dcd830d1ce997a1ce54e2ee2b4e4fe98fa` |
| `MLP/stencil/data/run8/acquisition/round40_selected.npz` | `6c983ebb98b7db3d4f369494cb4cfd1b02d4d066981d83b7bf2e4be4ec9c517e` |
| `MLP/stencil/data/run8/acquisition/round4_selected.json` | `58da2e2da582d0d64c75f3ddba08d96ad25572703c2010565ec7ad4f24175ade` |
| `MLP/stencil/data/run8/acquisition/round4_selected.npz` | `9bb89e1b83cec88d0145303d69602f763aa2eda6a19655361631147c1c0ff496` |
| `MLP/stencil/data/run8/acquisition/round5.json` | `e066c7717db3f62c2898317f5932d8ae01d1136ff6f8c637fc445b25561152f4` |
| `MLP/stencil/data/run8/acquisition/round5_selected.json` | `4a83b469567a83c49971196afd7dfcd16fd92b179bdae3aee68472c392776a35` |
| `MLP/stencil/data/run8/acquisition/round5_selected.npz` | `e71ce88e163ba0fe680decfd4354ecf54fa50bcaa49979743bfff95fe7ee5d2f` |
| `MLP/stencil/data/run8/acquisition/round6.json` | `3e9189f6b701effbb211c4de9e3eeff1677268fe4fea4fdb968bb151f34084f2` |
| `MLP/stencil/data/run8/acquisition/round6_selected.json` | `791f904a5895f51320aad973ee198e552d54720f53bac24660972fd35fea6a9e` |
| `MLP/stencil/data/run8/acquisition/round6_selected.npz` | `5ff12296d7c56ebe88d95f0b7672da7e7211cc39dc16a1b75b52872c4882d33c` |
| `MLP/stencil/data/run8/acquisition/round7.json` | `8358af41a450909b532213ed5dfacdfe6ae4718eb8c6d06ce210ebe8a60c1e4e` |
| `MLP/stencil/data/run8/acquisition/round7_selected.json` | `f153d5fb31d972ddccfa4a0d19d51f0890b054e6069ca5b7d596f918b81a67fc` |
| `MLP/stencil/data/run8/acquisition/round7_selected.npz` | `99d74134f390a7ebca773042a62a2062b86141262329e929e33e7cc47630354d` |
| `MLP/stencil/data/run8/acquisition/round8.json` | `77fb9f8d46950581fdf2f420caa201c9ffe886c035221b5aabe2fe8e7c568110` |
| `MLP/stencil/data/run8/acquisition/round8_selected.json` | `af916a193a8f312782a19395aeb750ae1653986d577c6dab00f74e2d8098bc66` |
| `MLP/stencil/data/run8/acquisition/round8_selected.npz` | `8e3eabe2dd1aaaf98604461e81deaab0fdbdf3ed3df79858f23f0f1be9813355` |
| `MLP/stencil/data/run8/acquisition/round9.json` | `724d553dfecab09b3f6ffb06d3627a1d8c8ed4649b4d4decb0be4b65769e38d4` |
| `MLP/stencil/data/run8/acquisition/round9_selected.json` | `11e2d7a8662afe956e5716cf79128ebff4788bf03dab3fc39e51752feb95f8ed` |
| `MLP/stencil/data/run8/acquisition/round9_selected.npz` | `ed0f0e5d2a831900fdbed2e63477a2ce1a7a530fd7b11cda5fdc032531f623ab` |
| `MLP/stencil/data/run8/acquisition/state_round1.json` | `b4b4a1c93295e0f6b6fd2bb9c35e99fa0d81c6b5bb6b0efa725ed8fe2d791516` |
| `MLP/stencil/data/run8/acquisition/state_round10.json` | `da31657623e3c7c483e3515fbabaeabdee7f5bc2afef389ab02be7a811724d27` |
| `MLP/stencil/data/run8/acquisition/state_round11.json` | `1944b3a152db8b246120671280ba508325234417a44c08d5f9d84e4301da74eb` |
| `MLP/stencil/data/run8/acquisition/state_round12.json` | `2bc6d737cb51f394f06b86a0d12908cae3870c25862ec740db8f52ee78fd847f` |
| `MLP/stencil/data/run8/acquisition/state_round13.json` | `b3331e8e0548b4e0fbc4282751a0c38f9e4c7a4ca45d9d036f8039a6dde09cf3` |
| `MLP/stencil/data/run8/acquisition/state_round14.json` | `b946d24932f57a99d2588e9a98f3c1795134a9412b3754fac79da878b8a02799` |
| `MLP/stencil/data/run8/acquisition/state_round15.json` | `6fd476bfe980543d113ee2bc9cd39a9c3b88960fbb8af83bd81bef4f225710c2` |
| `MLP/stencil/data/run8/acquisition/state_round16.json` | `8ac40900cfb3a57986dea5c83a86f517c9dae1d6ac1dc38f8556651367fb7915` |
| `MLP/stencil/data/run8/acquisition/state_round17.json` | `de8f289db0089c65a129d611726c670487e121b507c0d843153b3ef8d4fde6b7` |
| `MLP/stencil/data/run8/acquisition/state_round18.json` | `85b04eb6847cd8faeac02bb30169cee65ca4699ac48bdb5d0fc74f4d2d938a4e` |
| `MLP/stencil/data/run8/acquisition/state_round19.json` | `b1b8ac69bef1703c7d6e342af3977122d80293bd9e52c7b7467be23119b061e6` |
| `MLP/stencil/data/run8/acquisition/state_round2.json` | `dbd2b7566eecc623b926f0866f5449e7eab762debdd034ca1bdffa089562046a` |
| `MLP/stencil/data/run8/acquisition/state_round20.json` | `d624f378f801b2e26a9b0211084e86c093e920c9edd7f475eeedeb70bdad78f6` |
| `MLP/stencil/data/run8/acquisition/state_round21.json` | `6d1096b1d9f84a2193d6c113b879d75a15c7eec911ad0a35a884993c0e9d6a49` |
| `MLP/stencil/data/run8/acquisition/state_round22.json` | `228db2da62e78cb7084c94ecdc1ee9b099ccd2d0629c3dd1dd6be61ec49d310e` |
| `MLP/stencil/data/run8/acquisition/state_round23.json` | `0bf07fc0e86032a5eefe9390ead1d0934af0eb7d3d4a6f60f0ba145ab0515f2c` |
| `MLP/stencil/data/run8/acquisition/state_round24.json` | `b57071ad87c71e1a602eb297f3adb962d6f854cb6f6e7d99d351f299f1b8fc2b` |
| `MLP/stencil/data/run8/acquisition/state_round25.json` | `d485b27d9a5920cd2a26516a65844b9ba7599677ca2f89ff67887ace2cbea5f1` |
| `MLP/stencil/data/run8/acquisition/state_round26.json` | `6064f81d92a7c3d36d4db9814de878ac8021c957c36fe8ba7e8853c5990b3828` |
| `MLP/stencil/data/run8/acquisition/state_round27.json` | `bfa585052f08eef7804b3452f823c2780f24d483852e1e7bddd5d9b46462939d` |
| `MLP/stencil/data/run8/acquisition/state_round28.json` | `4923a1097329f29a86867310d5e039c9f48d81a03ff24a337867ec7cd8ffbd8c` |
| `MLP/stencil/data/run8/acquisition/state_round29.json` | `ecefc05071343b90286800ac82d876f60cd1de5f90d005c72465973793ab993f` |
| `MLP/stencil/data/run8/acquisition/state_round3.json` | `1ac1fa228cb8924448d322ebce3e581ede24d7b2053b47cf263bb58f3fa27c68` |
| `MLP/stencil/data/run8/acquisition/state_round30.json` | `2ee5e562d049d4de2460184a7fac2538edc7f11dbd54288af776083ecbb67163` |
| `MLP/stencil/data/run8/acquisition/state_round31.json` | `d38eabd976635b95bb8bbf627b0c0862c31836dcee6fffdb68225bc167f116b9` |
| `MLP/stencil/data/run8/acquisition/state_round32.json` | `1c7faf40361a3eff8a679e2394ab2080052e81e474edbd2a908894c28d4354fd` |
| `MLP/stencil/data/run8/acquisition/state_round33.json` | `500eea63ec0cbdece18c67314263e05ac4deb1aa9865a3a67b9c62bd0fe5868a` |
| `MLP/stencil/data/run8/acquisition/state_round34.json` | `1722ba082d80484421273b4061f73c707e4f499b1dca6f9a4efc4c0f1e0a2419` |
| `MLP/stencil/data/run8/acquisition/state_round35.json` | `222304abf0384b9fbc0d91ec1ee187c02eca3c1a9ee97a6ac8bf9adf86aa1f6c` |
| `MLP/stencil/data/run8/acquisition/state_round36.json` | `b974528adb31244a2dca2b900a05611275474af5a2cd58156e52de0759579687` |
| `MLP/stencil/data/run8/acquisition/state_round37.json` | `df9e732a58d09f838b1e6955102577cb8ea899c2cc87636c9d2ff98ef01cd494` |
| `MLP/stencil/data/run8/acquisition/state_round38.json` | `02715825948acedd5fa6a8f7725c0b4e3311209d66c6dcef9dd0dd46e1c46a7b` |
| `MLP/stencil/data/run8/acquisition/state_round39.json` | `5ea345ca80890a86e52388eeaf6b24a8e9308bf94bdcbb25d3216b7bc9b53618` |
| `MLP/stencil/data/run8/acquisition/state_round4.json` | `d998ef70deb666d6acfc4f06650f611d768272a464ee0da1589a12fee9bc5162` |
| `MLP/stencil/data/run8/acquisition/state_round40.json` | `bd4cd1a810a8af9a7979bdaf0b748bb3ab2b6683a160ed11257fe7d2ff9d835a` |
| `MLP/stencil/data/run8/acquisition/state_round5.json` | `477ea6467d72f310ccba10870400dbd3f33189ea4dd1d56dc080bf277bf6738d` |
| `MLP/stencil/data/run8/acquisition/state_round6.json` | `045251bb5986b516bccd8c2236fd5eeb3c026b161ab7755e9e4693275c5884c3` |
| `MLP/stencil/data/run8/acquisition/state_round7.json` | `5b3a1704626c1001b18c357932e7f24c4a5067ba2fb8ea74a26d62e66bb5644c` |
| `MLP/stencil/data/run8/acquisition/state_round8.json` | `3ed5272e729acafa1a429a84b0486b27543e494cd3f49be94096b0f79233347e` |
| `MLP/stencil/data/run8/acquisition/state_round9.json` | `50bf5a70a41ed4b632ab077382505233cd6b3a42eb8d8933987537cfaf5937d5` |
| `MLP/stencil/data/run8/acquisition_state.json` | `bd4cd1a810a8af9a7979bdaf0b748bb3ab2b6683a160ed11257fe7d2ff9d835a` |
| `MLP/stencil/data/run8/base_500.h5` | `66af0fc0f0122d9119e69436ab6f732308eb45ea530150564eae603758dd721d` |
| `MLP/stencil/data/run8/evaluation/costs.csv` | `190b5f52adb51d214d0a8b6cd65156dae20233ed1517286ac247168c4c9e4384` |
| `MLP/stencil/data/run8/evaluation/metrics.csv` | `42278022f3ed89f32174bfa80ee47caff06aaa51e7be22b00355e819b9902c57` |
| `MLP/stencil/data/run8/evaluation/powers.csv` | `eefc73ad42360debf1d5f14396446c193a5c85c5ccab303f0c612a575a24501a` |
| `MLP/stencil/data/run8/evaluation/summary.json` | `68431656b8e693df3383072306cb9a004b92aeba5f095396a40a8bf607a4b491` |
| `MLP/stencil/data/run8/evaluation_25.h5` | `84a45e7c8fd59119fb57cbe7ea17fbfb7081503b6165b6d271b7e04cd78fdb85` |
| `MLP/stencil/data/run8/evaluation_25_samples.csv` | `cb41b8b75158d55601dc1d842206ce5ee361da970688ef9ed479aa789eb6667f` |
| `MLP/stencil/data/run8/experiment_manifest.json` | `d0cc8de7c125a3e3647aa8386c789f0b9e0e16c6d25545b031207f9c28907167` |
| `MLP/stencil/data/run8/final_result.pkl` | `90889635cf4996448f11bd7ae8a0ec787d10960ee1d9e8958815061e7395b5b9` |
| `MLP/stencil/data/run8/initial_extra_train_85.h5` | `8e661bdf5f6bfa6abc3f855e07ca45abcd95b25833a14393db867ad0cfd41b18` |
| `MLP/stencil/data/run8/initial_extra_train_85_samples.csv` | `1d440788dc5271984a2251931ebe439870994fc0e0a739dff7596d1c0ce01841` |
| `MLP/stencil/data/run8/initial_samples.csv` | `675972b6b00ecbc2a8e6b9aa27e72cc9ff5a2467465a76b6e8f4f29515e63a8f` |
| `MLP/stencil/data/run8/metadata.json` | `469017dd8a391adafe04e282e119cb8db4fe27484c8bef93e451cc828515f606` |
| `MLP/stencil/data/run8/round1.h5` | `83b22cfa11aeaeaa98fa5ca16a650f081b85bce563e116acf72bffe9db5bcd52` |
| `MLP/stencil/data/run8/round10.h5` | `e8197eb3d65e5f3856db609cb51ceb31f493a2686898fa56c28939e39e743864` |
| `MLP/stencil/data/run8/round11.h5` | `85fe5d8306ebaa88480f2897105d67c50dc049a4160b917112387d2bad1f6ce7` |
| `MLP/stencil/data/run8/round12.h5` | `169ffb94ab69fcd6febbe8a352b6a157a775e6bf73a7142109d389e1c373a41e` |
| `MLP/stencil/data/run8/round13.h5` | `9f0272cd165424e3886e01b85fde30956ba71273ce802991ebebc11da63ba81c` |
| `MLP/stencil/data/run8/round14.h5` | `d7399d2047eb0c205640f99df705cc2bc349d7e77a7df09e17e66bf646d68daf` |
| `MLP/stencil/data/run8/round15.h5` | `507ba896c68ffde27f3a9f272314b283714879d1150839f892dd8537e53e77dd` |
| `MLP/stencil/data/run8/round16.h5` | `33ae42c5cd5da11de98e3dacdc4085fa350ca52ce6a0bf7ae3c5410af955bb40` |
| `MLP/stencil/data/run8/round17.h5` | `0e9b8b49b3ea7cf27e8b638223fced5bebb5df13b0a03eaf49ffffac91f8ae26` |
| `MLP/stencil/data/run8/round18.h5` | `ff9bba3508c1b9b4f6e9d0d5455a6ac90ed08254c44e3d8f9c23b1d48ecd5db0` |
| `MLP/stencil/data/run8/round19.h5` | `fc56b9e82d51fd51d167901349606e17e06e439d8bb79d6bead88db444844355` |
| `MLP/stencil/data/run8/round2.h5` | `eb16d8da7251d10f60e0b66e3d19a1cc5468a6f0b66e4e13b9819ec45c531a66` |
| `MLP/stencil/data/run8/round20.h5` | `f38dae08b4e6b718251f34c9512b67e4185e0ad2b5723ae796f0fa9b3ae7a9b3` |
| `MLP/stencil/data/run8/round21.h5` | `61a4c4dc2d23a017452685120de25aae84fb56b5d1477d27492df2b6a26bb3a4` |
| `MLP/stencil/data/run8/round22.h5` | `b3d4bdfd21f5f85dd39313f6803be58e7271bf5b6f7c65ad14dedb1cb7713239` |
| `MLP/stencil/data/run8/round23.h5` | `cd916c3d601815031b7cbb7784d306eaa6e60425e03bbba30a6dab6dae1cd9d2` |
| `MLP/stencil/data/run8/round24.h5` | `3fb47c1f9bb3e330f40591b784c511b1b483413039d4487df03229f7d9ce6361` |
| `MLP/stencil/data/run8/round25.h5` | `c2b06dab4902b1d75eadfa1419d144a701b3243eb3db8a28c30fc8467bc5a3d3` |
| `MLP/stencil/data/run8/round26.h5` | `7e4cbf08b6447251f8363e7dd480a40ba6fd0d3624cbff2422639c358b2dedea` |
| `MLP/stencil/data/run8/round27.h5` | `303aa4327ee3cddcc712a34d45efe5b5660df12aea7ec3e0c51ec9ae94c84897` |
| `MLP/stencil/data/run8/round28.h5` | `23ca2bd4ce46cb565c791d185b3396815ab3703c0a66b2671312516f50bdb0b0` |
| `MLP/stencil/data/run8/round29.h5` | `702627c9f9a8ddfbb6eeb45c57b637b6d0fc897bdc3312079f158d93321ea553` |
| `MLP/stencil/data/run8/round3.h5` | `f732505f735e16118d874856ed81f7a404151e5824fc0ec0a487b3a33f0d3119` |
| `MLP/stencil/data/run8/round30.h5` | `e12c114a704dab28c2bb47e453b865554fde341ea51478bee110175923872651` |
| `MLP/stencil/data/run8/round31.h5` | `da5809ff5b2e8e6ef6a54136320d05cabf95f3fe430b5946279d0d636be3541c` |
| `MLP/stencil/data/run8/round32.h5` | `401dba3bd74e069d8228b333522de95b26f8aa87b5e8cd0ea87cc256c647ebcb` |
| `MLP/stencil/data/run8/round33.h5` | `6c1271120f1ea6b706b41ce5598406972ab04b59fa2483afa9b42a6be27361bf` |
| `MLP/stencil/data/run8/round34.h5` | `63ee618533cc932f1542d77d1e3993b9210bb3421fa3669560dba9fa69398d58` |
| `MLP/stencil/data/run8/round35.h5` | `d113e5ab31239061631c0f462933645888cb91942e74661061582bbbd0c21c15` |
| `MLP/stencil/data/run8/round36.h5` | `704970c96b75f4404e1401a110a5d85397920480cfc22d4beabbdaa8a305525d` |
| `MLP/stencil/data/run8/round37.h5` | `d86e65d8fa34a61c325380010e4a286a3655d52f48d9ebb2f9a8815de08548cb` |
| `MLP/stencil/data/run8/round38.h5` | `35e7f9e5abcd08e934939de91914ee59371d56a689a37edf65a3f4add3d99038` |
| `MLP/stencil/data/run8/round39.h5` | `a11898178f3bb0a2c243a230e39941be93eebae61f9aeb69660c8f7d312aab5a` |
| `MLP/stencil/data/run8/round4.h5` | `4b916002f75fec874585d01a815ed13b8cc5764dbf943fda5907190b0d8f215f` |
| `MLP/stencil/data/run8/round40.h5` | `ee093543dcd779f6320ab9fa7758319b63d3e5a638b1485354a25d7cd4794743` |
| `MLP/stencil/data/run8/round5.h5` | `d5709176e7292d1fb5eb18d4be0044c54f0c50cddb2c665b602041565bc16b3f` |
| `MLP/stencil/data/run8/round6.h5` | `3bb290cf573bf78cbfd5802e11d71e6b1caf2fa900f71a7c9836f5ef9cebd092` |
| `MLP/stencil/data/run8/round7.h5` | `b6c55e0715ebf1f111020c3e7e0ec1185db1112f72112282405b19ce23c9bf98` |
| `MLP/stencil/data/run8/round8.h5` | `f210ce1dcb925222e21208d4fc8423fdeef9fe116c4124d40387ad8cd8443192` |
| `MLP/stencil/data/run8/round9.h5` | `ec0b57d715b462b3eb7c50e6aa7b53dbd64225b9f7aa4a9c3ec63f33983f0762` |
| `MLP/stencil/data.py` | `6b99e639a1a590ee0d5bde47711a217740af8f4318840a801cd275848799796f` |
| `MLP/stencil/finetune.py` | `824bc000e104a308a47ee2463c13b55bc4a1c30f25fed97dcd3fbec4c6d18cc4` |
| `MLP/stencil/losses.py` | `9a8773b11d13652d424fce0e9f9fc588d233448983f690063586f87eadca462e` |
| `MLP/stencil/model.py` | `7435b0d11dea55eb24654cbd991f8c447cee79a1532fac1c406b27ad6b28e89c` |
| `MLP/stencil/models/run8/base_500_stencil.pt` | `540b105a8e0331744db1c3b01321059de6ef986f1ef33f944e0e5768ca043683` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round1.pt` | `1f56b2734b7e339da4cd6860d62c80c7b68d1b52237f4d30d47843589dae05cb` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round1.txt` | `e7f713b9b0a1d311bf92e14098acae79fa39b6cd75b45e571d096862d4e65aab` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round10.pt` | `53ff923af8103ad9ce4fa4e37e26180a962423b63a502164ef1f4443efede600` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round10.txt` | `b03c59982665eb7446aa40cc2411ef0a15e2bc9cd9e97d83170371e6407e6a81` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round11.pt` | `43d9ea5b81e9aac5e621957635b428335cc8faa47640ff9645e9acf6d7f75c55` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round11.txt` | `24f6be2e842465489200e4afca43c9ddbff463aa230304288498d8db967fc54a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round12.pt` | `b4f92f49cb00360b032e8d86ca880e76055a4e57b8c6fee4e96224307a4dd386` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round12.txt` | `b465333968c057f8db09ef0409cdc74b5a7617a8e61424ee03b403df1bc10461` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round13.pt` | `076062716e34be2cddac0b24a4e574d840195f9edfa35ad2351e51a60c66824a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round13.txt` | `b2c9054fc0fa806cb770b654ebbc16399d6d16a633d854c513d3ef049cf4a56a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round14.pt` | `0b553085f31f0eb00d0dbb694c7982e641e0e72fb2a3501de6bc26b2accdc14d` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round14.txt` | `16221c71383d392b612427394c9415e669fc1ece4cc4157c943cdc0ec51e4a94` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round15.pt` | `8303e2c4e20c9ff87dbe3a58622eb279a75fd76977e37ba3a8a7d896ec104ed0` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round15.txt` | `fcd8afc7949b9e74d01e0926526378dbcc6d1706106b5dde90d8ffeff5dac791` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round16.pt` | `090ba210e3edff14a96aecfc1c5a9368380fef9bee88ad31155b75c08f984045` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round16.txt` | `a2e0278a36db964b8bdd1442692ebb1c21b83d677acb9337babe274b6cd0c7c8` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round17.pt` | `cdb7dad80a278fbb4ab2b24cf253f0bb41f97116eff95ae188725ce6374a15cf` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round17.txt` | `a08ee2704c2e88a5c99eb53002967851bbd26a85b3dfb0d57d0166451089b9b1` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round18.pt` | `0d96ebea517d053bc4850eef7f9dfe2d0fff003cb54ade8784b3ff9acc313e60` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round18.txt` | `e8e4490d95d29787d8d1777b4dc1e67ce92d4dd10471ab349e69ab0eb50d846c` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round19.pt` | `4fbf5e9698231fe7e791166d007d270e1f101d975fa47a427945c0830f9c4254` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round19.txt` | `9fa59d2c55b91e2dc4447ad1c206f16bb26ec6739454d8e2bf3fe94e16ba4a83` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round2.pt` | `f9e7f93d8fd89c1bcee462f2cb2991651fb48b13d11d0c18a92d6dbaeb730e90` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round2.txt` | `088104dae320ab0e85bbd88dd3b1228ce695cbc3cc3a780532b15201ac909ef2` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round20.pt` | `7e3657cd5d36092745cc774206e0fc375d257c32c31c984169813e5603df5f87` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round20.txt` | `4dba81a7265be5d7847f09de0c7bf3a18206b9f3e7899ac74a5dc97e79a3f196` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round21.pt` | `1aefcf5b782728503ce8bf33de30bd0b78a891a020df1e760075d23b2cebeea6` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round21.txt` | `434f088bb003bc1d3d5dc898410c70a0d1208aef55e55f57fa67357e4f22fb9a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round22.pt` | `055eae909f9171d5e2156e01799ec1f9fac13cff0cfb9c60b5fd974ae8a8bfb8` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round22.txt` | `1a74ae204d231b74329bf6746ae3c2ec67107cc8db00db3b58ae2fae14d5df5d` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round23.pt` | `324f3cef652b1c382f1b78185e0cf843577809e533f2a112c421b5abe055cd7d` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round23.txt` | `0b58d0bd48f7c1ef72f8c5fec13c1f219eda124817a4023dcbf41ea4262719a2` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round24.pt` | `59c77be67e7e94933fc9d6be77b7ae7e516e236cc80abf23477c57fa1a898549` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round24.txt` | `15dc74d0e4930b24f126a6e4a37bca9da31e803066312e17f65ea269539e635f` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round25.pt` | `b3820475b2b69f5647f05ae1b5eef8036d5c2ca5ee6c781be01514aefc6d3d4a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round25.txt` | `64428e71791d2a6325d3075c9b77f1f7a89446a7b306ceb158dd291a1f3b5243` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round26.pt` | `9faeaa66015aa5206f70b323ab487f421849c4043b286a49e16fc00b3c29a1d3` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round26.txt` | `b2d17abf8cfc13acca53163e997835e44f8cf6e3bd86711e4154390c9ed13d66` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round27.pt` | `8eebb974d460961b457fffa6a45fb8478bf281309add6370da630e70edeb67e3` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round27.txt` | `05b0e3280310864e46d8f1f29a80ffc9b4a1fd29a63190e3c7b7051183f81d1e` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round28.pt` | `d877cee7184cbdfdedac0761290b168fdad6df42aa10bdef2a561273b9c0e508` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round28.txt` | `0f48588d135d913bb9502a08688c594ea608b7d11ad3d209132f6d78af90c1df` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round29.pt` | `673d65ee0e00ada67802b46429da7d0a9c1a8c1a28992ca038a87644d2c93f8f` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round29.txt` | `b1a180787e546975914dd9d4c2d00d30029aca21d6f16d7e1a7b5966dc9f353b` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round3.pt` | `4ddc6f4664e29168cb88573cdcb6b90729018ed8a9527f4a859b1d33d1200624` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round3.txt` | `185cf28e23e02967c14a91c190500abc85549a239f3ec6407dd2b18c38e27cae` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round30.pt` | `027489e31845fdd10e16326e944b5558bc3d0143e6496b5d90ffabac26d71b4f` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round30.txt` | `2ffc44fbfefaff871e6198c0145b79876f41dea453ae71b4c88583ae52163983` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round31.pt` | `f52f6c5974aff2a4563f92e4b32d37475ce261f872df5a3617f1a2b20198b4c0` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round31.txt` | `94fb058172c6d97bb1ec5f0c207c58b68a705ae8b7be041fd0c98abd9c006730` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round32.pt` | `399675e1aec1eb70f22935f461bcfec60be234af259784b2db22b02b4bb4760f` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round32.txt` | `87c01e407ec904308b120caa6bc1c7fe0086e68b038a73a3756d1b03ff8fc969` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round33.pt` | `82bbe10249c206c9d90a3a70816ccc392364017e1eb7f0b26427fb20604476cb` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round33.txt` | `67b3934337e0537b8ea3f17037a26f64dc7c65fb38f55b2459f87c77fde4a2d4` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round34.pt` | `4e1a657b4d4fd58603dae61c96aeca0403f06e316f645afc5cb6cbdfb1d9871c` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round34.txt` | `a32ff8ecd25237bddee3dfeb47d59f403034e50617e96040fa6ec1f76ce8ca49` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round35.pt` | `e23c14fe7aa01728ae018b7e0f5d15fd04856a654b4cc9fda465443200b018ee` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round35.txt` | `6a67f10bcd695e5225f50a52bc6c3d4b5874366163547ccf1a69479808fd1389` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round36.pt` | `ae6dba2b7abf87c173c266213291a59ef4984a5e333bd98086440694f6788b31` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round36.txt` | `7a82791f380de8186c35a83b8cc1f2e1a77f13b078021c79e6f6a6dd74ef7129` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round37.pt` | `66066eeff01f060bf66f07449824fdb83f04cd0e925bdc438ed6e52792c6f285` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round37.txt` | `f497145a923c9661df77d3644e386a542218df549a0e9736bf09968d7ccc8bee` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round38.pt` | `8124bde53fe3cd0add2234d28b92fa78b6448da20c447a118cc03aecb4b4484d` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round38.txt` | `a96b1f1fb6e9a812160a664ce8ebed25414aeef4c5b0803874736cee2abb25bc` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round39.pt` | `80c90e962ac8d07fb52a124b3af757c2b0572a733b8b344a945c1ee3f1c6fdb7` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round39.txt` | `40009eb02e41c58948d9824d6a80bff464b7801d4b537b9e231c337be9cc8d1f` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round4.pt` | `237ee37dc5818caa0940cc4964cd0964c56bca0314e02d51d58f5a8d2bfa93d5` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round4.txt` | `e2e1080af02225345133550444355fe513cc135d01dc47bcad7ccd833455bbfe` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round40.pt` | `e0b0b821f02c01b08c958f470d2acbd4ce977a7d641fd37721406a587829df92` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round40.txt` | `0395ce5407819b1b3eb9ec98801c458d46ee68b070620a6f961aa048b20709dd` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round5.pt` | `5800d775f76a8993bdc3d1f95611802fd728b7b0a0acf63aee6dfb523aa868fd` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round5.txt` | `b2803537b6c4ee7157b037089be2923aeb6986282783f09b65f6fedf4bc985d0` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round6.pt` | `5847b0e0343d3d66031e4fda88384d24cb428c758e558ea4aa9de13bba947457` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round6.txt` | `0b7980c293586702d2766a87d42d194dba13ae8d194dc5f02d94d6c579528e80` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round7.pt` | `5a810c0da4e1e09f475cc4f9fce69d9fc266e186bef231127167d8362df38436` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round7.txt` | `a3b832d51e597ec2b89583b379673d9c719a7a99a9fba4aff0e553daa01b44ab` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round8.pt` | `83ee1dc2fcd3fa0c1ef619396d3675786e62d655e0c6f2777f8bfe023ddddc3e` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round8.txt` | `582eaa50e3c8a2234ac260f64ee89efbf13c81129b9b6c3e81cdb27074cffd7a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round9.pt` | `4958e16c8beb45428868b7f128fb79126bac3820fff3633c0adc9ddcf22bf33a` |
| `MLP/stencil/models/run8/stencil_predictor_finetuned_round9.txt` | `ce0ded39dd9253fc2a6a29d707b9e07c3090664106f50c4ffbfd3abd223be84a` |
| `MLP/stencil/training.py` | `eaf5644ff685a7a9eb368573e081dde1d8d4197e2d62fcc7fd95b7412f284708` |
| `analysis/surrogate_diagnostics/check_stencil_run8_finetuning.py` | `b7b3836c7afe14774f17d45d14afe2c875e617ab58d5feae318bb2f64968056c` |
| `GNN/data/subspace/full_cost_map_finesse_p_ITM_p2_i_50x50.npz` | `711516399be75c4a4803b2870a0e1f9ff11dd287d7737bb0d6f6657ef86c189e` |
| `MLP/stencil/models/run2/base_500_stencil.pt` | `7695f9c87632e125d6a54dffdef6f831eea38ff6a290a20d34fc5bbe99dca44a` |
