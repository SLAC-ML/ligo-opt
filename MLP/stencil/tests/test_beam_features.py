"""Beam feature contracts and small end-to-end fits; no power simulations."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from MLP.stencil.features import (
    BEAM_MODE, ROC_MODE, build_feature_batch, cohort_features, encode_inputs,
    make_feature_config, trace_nominal_features,
)
from MLP.stencil.model import build_stencil_predictor, decode_outputs
from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.training import train_base_power_predictor, preflight_stencil_training
from MLP.stencil.finetune import run_finetune
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.stencil.data import StencilDataset
from MLP.stencil.tests.test_stable_training import write_stencils
from utils.finesse_base import gnn_base_kat


class FeatureMathTests(unittest.TestCase):
    def test_encoder_units_order_and_positive_radius_contract(self):
        np.testing.assert_allclose(encode_inputs([[-2000.,2500.]], [[.05,.06]], feature_mode=BEAM_MODE),
                                   [[-2000.,2500.,np.log(.05),np.log(.06)]])
        np.testing.assert_array_equal(encode_inputs([[-2000.,2500.]]),[[-2000.,2500.]])
        for bad in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                encode_inputs([[-2000.,2500.]], [[bad,.06]], feature_mode=BEAM_MODE)

    def test_g_gate_precedes_trace_and_invalid_features_are_unavailable(self):
        with patch('MLP.stencil.features.trace_nominal_features') as trace:
            result=build_feature_batch([[-1500.,2000.],[-2000.,2000.]])
        trace.assert_not_called()
        self.assertFalse(result.valid.any())
        self.assertTrue(np.isnan(result.inputs).all())
        with patch('MLP.stencil.features.trace_nominal_features') as trace:
            old=build_feature_batch([[-1500.,2000.]], feature_mode=ROC_MODE)
        trace.assert_not_called()
        self.assertTrue(old.valid.all())

    def test_nominal_trace_and_batch_encoder_agree_and_cache_exact_geometry(self):
        config=make_feature_config()
        q,radii,error=trace_nominal_features(gnn_base_kat.deepcopy())
        self.assertIsNone(error)
        np.testing.assert_allclose(radii,[.052991621527168055,.061960804047321995],rtol=1e-10,atol=1e-12)
        cache={}
        with patch('MLP.stencil.features.trace_nominal_features',wraps=trace_nominal_features) as trace:
            one=build_feature_batch([[-1934.,2245.]],feature_config=config,cache=cache)
            two=build_feature_batch([[-1934.,2245.]],feature_config=config,cache=cache)
        self.assertEqual(trace.call_count,1)
        np.testing.assert_array_equal(one.inputs,two.inputs)
        np.testing.assert_allclose(one.radii[0],radii,rtol=1e-10,atol=1e-12)
        self.assertEqual(one.nominal_q[0],q)

    def test_disk_cache_roundtrip_and_stale_contract_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'features.npz';config=make_feature_config()
            a,record=cohort_features([[-1934.,2245.]],['id'],['training'],config,path=path)
            with patch('MLP.stencil.features.trace_nominal_features') as trace:
                b,again=cohort_features([[-1934.,2245.]],['id'],['training'],config,path=path)
            trace.assert_not_called();np.testing.assert_array_equal(a,b);self.assertEqual(record,again)
            with self.assertRaises(ValueError):
                cohort_features([[-1934.,2245.]],['other'],['training'],config,path=path)
            path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaises(ValueError):
                cohort_features([[-1934.,2245.]],['id'],['training'],config,path=path)

    def test_optical_configuration_changes_are_not_silent_cache_misses(self):
        config=make_feature_config();kat=gnn_base_kat.deepcopy();kat.lambda0=1550e-9
        with self.assertRaises(ValueError):
            build_feature_batch([[-1934.,2245.]],kat,feature_config=config)

    def test_optical_fingerprint_ignores_regenerated_comments_and_blank_lines(self):
        config=make_feature_config()
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            script=gnn_base_kat.deepcopy().unparse()
        with patch('finesse.Model.unparse',return_value='\n# regenerated formatting\n'+script+'\n\n'):
            self.assertEqual(make_feature_config(),config)

    def test_missing_nodes_bad_radii_and_nonaxisymmetric_trace_fail(self):
        class Q:
            def __init__(self,w):self.w=w
            def __complex__(self):return 1+2j
        for wx,wy in ((0.,.05),(.05,np.nan),(.05,.06)):
            trace=SimpleNamespace(get=lambda node:SimpleNamespace(qx=Q(wx),qy=Q(wy)))
            kat=SimpleNamespace(cavArm=SimpleNamespace(is_stable=True),beam_trace=lambda:trace)
            q,radii,error=trace_nominal_features(kat)
            self.assertIsNotNone(error);self.assertTrue(np.isnan(radii).all())
        kat=SimpleNamespace(cavArm=SimpleNamespace(is_stable=True),
                            beam_trace=lambda:SimpleNamespace(get=lambda node:None))
        self.assertIsNotNone(trace_nominal_features(kat)[2])

    def test_required_cohort_failure_includes_design_identity(self):
        with patch('MLP.stencil.features.trace_nominal_features',return_value=(0j,np.full(2,np.nan),'bad trace')):
            with self.assertRaisesRegex(ValueError,'required_design.*bad trace'):
                cohort_features([[-1934.,2245.]],['required_design'],['training'],make_feature_config())


class BeamTrainingTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,self.previous_threads)
        patcher=patch.object(torch.cuda,'is_available',return_value=False);patcher.start();self.addCleanup(patcher.stop)
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.data=self.root/'base_50.h5';self.ref=self.root/'reference.pt';self.beam=self.root/'beam.pt'
        write_stencils(self.data,[(-2600.-20*i,2600.+20*i) for i in range(10)],zero_groups=(0,))
        self.config={'hidden_sizes':[8,8]}
        self.params={'n_epochs':1,'batch_size':10,'save_loss_interval':1,'print_interval':100,'delta_scale_multiplier':.1}
        with contextlib.redirect_stdout(io.StringIO()):
            train_base_power_predictor(self.data,self.ref,self.params,model_config=self.config)
        self.beam_config={**self.config,'input_size':4,'feature_mode':BEAM_MODE}
        self.settings={**self.params,'stability_policy':'all_five','reference_checkpoint':str(self.ref)}

    def train(self):
        with contextlib.redirect_stdout(io.StringIO()):
            train_base_power_predictor(self.data,self.beam,self.settings,model_config=self.beam_config)
        return load_checkpoint(self.beam,device='cpu')

    def test_training_normalization_sources_and_schema_roundtrip(self):
        model,payload=self.train();ref,old=load_checkpoint(self.ref,device='cpu')
        self.assertEqual(payload['schema_version'],2);self.assertEqual(old['schema_version'],1)
        torch.testing.assert_close(model.input_mean[:2],ref.input_mean,rtol=0,atol=0)
        torch.testing.assert_close(model.input_scale[:2],ref.input_scale,rtol=0,atol=0)
        data=StencilDataset(self.data);meta=payload['training_metadata']
        features=data.network_inputs(meta['eligible_train_group_indices'],feature_mode=BEAM_MODE)
        torch.testing.assert_close(model.input_mean[2:],features[:,2:].mean(0),rtol=0,atol=0)
        torch.testing.assert_close(model.input_scale[2:],features[:,2:].std(0,unbiased=False),rtol=0,atol=0)
        self.assertEqual(meta['delta_scale_w'],old['training_metadata']['delta_scale_w'])
        self.assertEqual(meta['training_group_count'],8);self.assertEqual(meta['validation_group_count'],2)
        self.assertEqual(len(meta['beam_normalization_training_group_ids']),8)
        self.assertTrue((self.root/'features/initial_features.npz').is_file())
        payload['feature_names'][2]='wrong';bad=self.root/'bad.pt';torch.save(payload,bad)
        with self.assertRaises(ValueError):load_checkpoint(bad,device='cpu')

    def test_train_inference_features_match_and_bad_candidate_skips_network(self):
        model,payload=self.train();predictor=StencilPowerPredictor(self.beam,device='cpu')
        rocs=np.array([[-2700.,2700.]])
        batch=build_feature_batch(rocs,feature_config=payload['feature_config'])
        with torch.inference_mode():
            z,delta=decode_outputs(model(torch.tensor(batch.inputs)))
            expected=torch.cat((z.expm1(),z.expm1()+delta),1).numpy()
        prediction=predictor.predict_stencil_batch(rocs,gnn_base_kat)[0]
        np.testing.assert_allclose(prediction.powers,expected[0],rtol=1e-10,atol=1e-12)
        from analysis.perturbation_cost_map_mlp import full_mlp_cost
        from MLP.stencil.predictor import stencil_cost
        from utils import calc
        with patch.object(calc,'RECORD_FULL_COST',False):
            self.assertAlmostEqual(full_mlp_cost(*rocs[0],predictor.detector,predictor),
                                   stencil_cost(prediction,predictor.detector))
        with patch.object(predictor.model,'forward') as forward,patch('MLP.stencil.features.trace_nominal_features') as trace:
            rejected=predictor.predict_stencil_batch([[-1500.,2000.]],gnn_base_kat)[0]
        forward.assert_not_called();trace.assert_not_called();self.assertFalse(all(rejected.valid_flags))

    def test_replay_keeps_four_statistics_and_reference_update_basis(self):
        _,first=self.train();write_stencils(self.root/'round1.h5',[(-2800.,2750.)])
        with contextlib.redirect_stdout(io.StringIO()):
            path=run_finetune(self.root,self.beam,str(self.root/'fit{}'),current_round=1,hyperparams=self.settings)
        model,second=load_checkpoint(path+'.pt',device='cpu')
        torch.testing.assert_close(model.input_mean,first['state_dict']['input_mean'],rtol=0,atol=0)
        torch.testing.assert_close(model.input_scale,first['state_dict']['input_scale'],rtol=0,atol=0)
        self.assertEqual(second['training_metadata']['reference_training_row_count'],45)
        self.assertEqual(second['training_metadata']['optimizer_updates_per_epoch'],5)
        self.assertEqual(second['training_metadata']['newest_round_weight'],10)
        self.assertTrue((self.root/'features/round1_features.npz').is_file())

    def test_power_label_changes_do_not_change_beam_inputs(self):
        data=StencilDataset(self.data)
        before=data.network_inputs([0,1],feature_mode=BEAM_MODE)
        data.y.fill_(100.);data.deltas.fill_(-500.)
        torch.testing.assert_close(before,data.network_inputs([0,1],feature_mode=BEAM_MODE),rtol=0,atol=0)


if __name__=='__main__':unittest.main()
