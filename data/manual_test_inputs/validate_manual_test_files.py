from pathlib import Path
import sys
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
from webapp.datasets import read_table_metadata, validate_columns
cases = [
    ('complaint', project_root / 'data/manual_test_inputs/测试投诉文件.xlsx'),
    ('petition', project_root / 'data/manual_test_inputs/测试信访文件.xlsx'),
    ('labels', project_root / 'data/manual_test_inputs/测试标注文件.xlsx'),
]
for source_type, path in cases:
    sheets, rows, cols, columns = read_table_metadata(path)
    validation = validate_columns(source_type, columns)
    print(source_type, path)
    print(' rows=', rows, 'cols=', cols, 'ok=', validation['ok'], 'missing=', validation['missing_required_columns'])
