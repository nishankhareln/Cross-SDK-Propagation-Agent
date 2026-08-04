1.Move the repo the AWS then open the terminal inside the folder.
Create and activate a Python environment.

Best choice on AWS: Python 3.10 or 3.11.

python3 -m venv .venv
source .venv/bin/activate
python --version

pip install --upgrade pip
pip install -r requirements.txt

pip install bitsandbytes

nvidia-smi


Step 5
Run a dry-run first. This checks config and training data without starting full training.


python scripts/train_code_adapter.py --adapter bugfixer --dry-run



Step 6
Train only the first adapter first: bugfixer.
python scripts/train_code_adapter.py --adapter bugfixer


step:7
python scripts/train_code_adapter.py --adapter unit_test_generator
python scripts/train_code_adapter.py --adapter docs_generator
python scripts/train_code_adapter.py --adapter code_styler
