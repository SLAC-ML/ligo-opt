"""Report rendering works independently of a particular shell's Pandoc PATH."""

import base64
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis.surrogate_diagnostics import render_findings


class ResolvePandocTests(unittest.TestCase):
    @staticmethod
    def executable(directory, name='pandoc'):
        path = Path(directory) / name
        path.write_text('#!/bin/sh\nexit 0\n')
        path.chmod(0o755)
        return path

    def test_missing_pandoc_and_optional_package_explains_saved_results_are_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            with (patch.dict(os.environ, {}, clear=True),
                  patch.object(render_findings.sys, 'executable', str(Path(directory) / 'python')),
                  patch.object(render_findings.shutil, 'which', return_value=None),
                  patch.dict('sys.modules', {'pypandoc': None})):
                with self.assertRaises(RuntimeError) as caught:
                    render_findings.resolve_pandoc()
        message = str(caught.exception).lower()
        self.assertIn('pandoc', message)
        self.assertIn('saved', message)
        self.assertTrue('result' in message or 'artifact' in message)

    def test_explicit_executable_takes_priority_over_environment_and_path(self):
        with tempfile.TemporaryDirectory() as directory:
            selected = self.executable(directory, 'selected-pandoc')
            other = self.executable(directory, 'other-pandoc')
            with (patch.dict(os.environ, {'PANDOC_PATH': str(other)}),
                  patch.object(render_findings.shutil, 'which', side_effect=lambda name:
                               str(selected) if str(name) == str(selected) else str(other))):
                actual = render_findings.resolve_pandoc(str(selected))
            self.assertEqual(Path(actual), selected)

    def test_environment_override_works_without_path_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            selected = self.executable(directory, 'configured-pandoc')
            with (patch.dict(os.environ, {'PANDOC_PATH': str(selected)}),
                  patch.object(render_findings.shutil, 'which', side_effect=lambda name:
                               str(selected) if str(name) == str(selected) else None)):
                actual = render_findings.resolve_pandoc()
            self.assertEqual(Path(actual), selected)

    def test_python_environment_executable_works_without_path_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            selected = self.executable(directory)
            python = self.executable(directory, 'python')
            with (patch.dict(os.environ, {}, clear=True),
                  patch.object(render_findings.sys, 'executable', str(python)),
                  patch.object(render_findings.shutil, 'which', return_value=None)):
                actual = render_findings.resolve_pandoc()
            self.assertEqual(Path(actual), selected)


class RenderFindingsTests(unittest.TestCase):
    def test_standalone_html_embeds_images_csv_json_and_explicit_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / 'report.md', root / 'report.html'
            template = root / 'style.html'
            source.write_text('# Report & evidence\n')
            template.write_text('<html><style>body { color: navy; }</style></html>')
            image = b'\x89PNG\r\n\x1a\nplaceholder-image'
            csv = 'name,value\nA& B,2\n'
            evidence = '{"value": "<saved>"}\n'
            (root / 'figure.png').write_bytes(image)
            (root / 'metrics.csv').write_text(csv)
            (root / 'summary.json').write_text(evidence)
            original_sources = {path: path.read_bytes() for path in root.iterdir()}
            converted = ('<h1>Report &amp; evidence</h1><img src="figure.png">'
                         '<a href="metrics.csv">Metrics</a>'
                         '<a href="summary.json">Summary</a>')
            with (patch.object(render_findings, 'resolve_pandoc', return_value='/chosen/pandoc') as resolve,
                  patch.object(render_findings.subprocess, 'run',
                               return_value=SimpleNamespace(stdout=converted)) as run):
                render_findings.render(source, destination, template=template, pandoc='/chosen/pandoc')
            resolve.assert_called_once_with('/chosen/pandoc')
            run.assert_called_once_with(
                ['/chosen/pandoc', '--from=gfm', '--to=html5', str(source)],
                check=True, capture_output=True, text=True,
            )
            document = destination.read_text()
            self.assertTrue(document.startswith('<!DOCTYPE html>'))
            self.assertIn('<title>Report &amp; evidence</title>', document)
            self.assertIn('<style>body { color: navy; }</style>', document)
            self.assertIn('data:image/png;base64,' + base64.b64encode(image).decode(), document)
            self.assertIn('data:text/csv;base64,' + base64.b64encode(csv.encode()).decode(), document)
            self.assertIn('data:application/json;base64,' + base64.b64encode(evidence.encode()).decode(), document)
            self.assertIn('href="#artifact-metrics-csv"', document)
            self.assertIn('href="#artifact-summary-json"', document)
            self.assertIn('A&amp; B', document)
            self.assertIn('&lt;saved&gt;', document)
            self.assertNotIn('src="figure.png"', document)
            for path, original in original_sources.items():
                self.assertEqual(path.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
