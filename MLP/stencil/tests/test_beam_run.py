"""Driver run5 reuses initial/evaluation powers instead of generating them."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from MLP.tests.test_run_selection import load_driver, write_initial_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BeamRunTests(unittest.TestCase):
    def test_run5_copies_extension_and_dispatches_four_input_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,_=write_initial_source(root)
            driver=load_driver(root,'MLP',variant='stencil',run_number=5,reuse_source=str(source))
            old=root/'MLP/stencil/data/run4';old.mkdir(parents=True)
            hashes={}
            for name in ('initial_extra_train_85.h5','initial_extra_train_85_samples.csv'):
                path=old/name;path.write_bytes(b'completed-existing-labels');hashes[str(path)]=digest(path)
            params=driver._active_training_settings()
            self.assertEqual(params[2]['input_size'],4)
            self.assertEqual(driver.FINETUNE_WEIGHT,100)
            with (patch('MLP.stencil.beam_run.validate_sources',return_value={'source_files':hashes}),
                  patch('MLP.stencil.training.preflight_stencil_training',return_value={
                      'training_group_count':80,'validation_group_count':15,'optimizer_updates_per_epoch':13}),
                  patch('MLP.stencil.training.train_base_power_predictor') as train,
                  patch.object(driver,'generate_initial_data') as generate,
                  patch('MLP.stencil.replenishment.simulate_training_extension') as extend,
                  patch.object(driver,'write_run_metadata') as metadata):
                driver._prepare_new_run()
            generate.assert_not_called();extend.assert_not_called();train.assert_called_once()
            self.assertEqual(train.call_args.kwargs['model_config']['input_size'],4)
            self.assertEqual(driver.SUPPLEMENTAL_TRAINING_PATH.read_bytes(),b'completed-existing-labels')
            self.assertEqual(len(metadata.call_args.kwargs['settings']['stencil']['input_names']),4)
            self.assertFalse(driver.RESERVED_TEST_PATH.exists())

    def test_source_preflight_failure_creates_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,_=write_initial_source(root)
            driver=load_driver(root,'MLP',variant='stencil',run_number=5,reuse_source=str(source))
            with patch('MLP.stencil.beam_run.validate_sources',side_effect=ValueError('source changed')):
                with self.assertRaisesRegex(ValueError,'source changed'):driver._prepare_new_run()
            self.assertFalse(driver.DATA_DIR.exists());self.assertFalse(driver.MODEL_DIR.exists())

    def test_postrun_reuses_test_labels_and_compares_ten_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            driver=load_driver(root,'MLP',variant='stencil',run_number=5)
            driver.DATA_DIR.mkdir(parents=True)
            (driver.DATA_DIR/'final_result.pkl').write_bytes(b'finished')
            paths=driver._reserved_evaluation_models()
            for path in paths.values():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'model')
            expected={label:digest(path) for label,path in paths.items() if 'run5_' not in label}
            (driver.DATA_DIR/'metadata.json').write_text(json.dumps({'settings':{'stencil':{'replenishment':{
                'comparison_checkpoint_sha256':expected}}}}))
            old=root/'MLP/stencil/data/run4';old.mkdir(parents=True)
            hashes={}
            for name in ('evaluation_25.h5','evaluation_25_samples.csv'):
                path=old/name;path.write_bytes(b'same-test-labels');hashes[str(path)]=digest(path)
            with (patch('MLP.stencil.replenishment.validate_manifest'),
                  patch('MLP.stencil.beam_run.validate_sources',return_value={'source_files':hashes}),
                  patch('MLP.stencil.replenishment.simulate_reserved_test') as simulate,
                  patch('MLP.stencil.evaluation.evaluate_reserved_test') as evaluate):
                driver._finish_reserved_evaluation()
            simulate.assert_not_called();evaluate.assert_called_once()
            self.assertEqual(len(evaluate.call_args.args[1]),10)
            self.assertEqual(driver.RESERVED_TEST_PATH.read_bytes(),b'same-test-labels')


if __name__=='__main__':unittest.main()
