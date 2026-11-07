"""Shared paths and artifact I/O. Outputs are kept outside the source folder."""

import csv
import hashlib
import importlib.metadata
import json
import os
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def versions():
    return {name: importlib.metadata.version(name) for name in
            ('numpy', 'opencv-python', 'scikit-learn', 'joblib', 'Pillow',
             'torch', 'torchvision', 'ultralytics', 'matplotlib', 'threadpoolctl')}


@dataclass
class Config:
    """Change paths here or through COMP9517_INPUTS / COMP9517_OUTPUTS."""

    project: Path = CODE_DIR.parent
    inputs: Path = None
    output: Path = None
    dataset: Path = None
    svm_run: Path = None
    yolo_handoff: Path = None
    validation_archive: Path = None
    test_archive: Path = None
    fusion_handoff: Path = None
    yolo_training_evidence: Path = None
    configs: Path = None
    evidence: Path = None

    def __post_init__(self):
        self.project = Path(self.project).resolve()
        self.inputs = Path(self.inputs or os.environ.get('COMP9517_INPUTS', self.project / 'input_materials')).resolve()
        self.output = Path(self.output or os.environ.get('COMP9517_OUTPUTS', self.project / 'outputs_clean')).resolve()
        self.configs = Path(self.configs or CODE_DIR / 'configs').resolve()
        self.evidence = Path(self.evidence or CODE_DIR / 'evidence').resolve()
        defaults = dict(dataset=self.inputs / 'Beach Bird Detection Dataset v1.0',
                        svm_run=self.inputs / 'pso_svm_outputs/full_812ca0e0576d',
                        yolo_handoff=self.inputs / 'YOLO_validation_handoff_maxdet1000_20261028',
                        validation_archive=CODE_DIR / 'predictions/validation',
                        test_archive=CODE_DIR / 'predictions/test',
                        fusion_handoff=self.configs / 'fusion',
                        yolo_training_evidence=self.evidence / 'yolo')
        for name, default in defaults.items():
            setattr(self, name, Path(getattr(self, name) or default).resolve())
        if self.output == CODE_DIR or CODE_DIR in self.output.parents:
            raise ValueError('Keep generated files outside useful_code.')

    @property
    def weights(self):
        return self.yolo_handoff / 'best.pt'

    @property
    def pso_trials(self):
        return self.evidence / 'svm/pso_trials.csv'

    @property
    def svm_settings(self):
        direct = self.svm_run / 'frozen_settings.json'
        return direct if direct.is_file() else self.configs / 'svm/frozen_settings.json'

    @property
    def yolo_training_log(self):
        supplied = self.yolo_training_evidence / 'results.csv'
        if supplied.is_file():
            return supplied
        return self.yolo_handoff / 'results.csv'

    def check_inputs(self, require_models=False, methods=None):
        """Check only selected detector inputs; omitted methods retain all-method checks."""
        selected = ('baseline_svm', 'pso_svm', 'yolo_full', 'yolo_fusion') if methods is None else (
            (methods,) if isinstance(methods, str) else tuple(methods))
        known = {'baseline_svm', 'pso_svm', 'yolo_full', 'yolo_fusion'}
        if not selected or len(set(selected)) != len(selected) or set(selected) - known:
            raise ValueError(f'Select one or more distinct supported detector methods: {selected}')
        needs_svm = any(m in ('baseline_svm', 'pso_svm') for m in selected)
        needs_yolo = any(m in ('yolo_full', 'yolo_fusion') for m in selected)
        required = [self.dataset / 'dataset_manifest.csv']
        if needs_svm:
            required.append(self.svm_settings)
        if require_models:
            if needs_svm:
                required.append(self.svm_run / 'models_LOCAL_ONLY.joblib')
            if needs_yolo:
                required.append(self.weights)
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError('Prepare external inputs as described in README.md; set Config paths for: '
                                    + ', '.join(missing))
        return {key: str(getattr(self, key)) for key in
                ('dataset', 'validation_archive', 'test_archive', 'evidence', 'output')}
