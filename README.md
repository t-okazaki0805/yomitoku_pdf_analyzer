# yomitoku-pdf-analyzer

yomitokuを用いたPDFレイアウト解析・OCR自動化スクリプト

## 概要
コマンドライン引数で指定した PDF ファイルを解析し、OCR 結果・レイアウト構造の可視化画像および JSON データを出力します。Python 3.10 以降の構文・型ヒントを活用し、推論デバイスは `CUDA → MPS → CPU` の順で自動判定します。

## セットアップ
```bash
pip install -r requirements.txt
```

## 使い方
1. 解析したい PDF ファイルのパスを引数に指定して実行します（1枚ずつ、またはスペース区切りで複数指定可能。ディレクトリ入力には対応していません）。
   ```bash
   python main.py pdf_test.pdf
   ```
   出力先や推論デバイスを変更したい場合は、`-o` / `--output` や `-d` / `--device` オプションを指定できます。
   ```bash
   python main.py pdf_test.pdf -o custom_output -d cpu
   ```
2. 結果は `output/`（または `-o` で指定したディレクトリ）配下の `{PDF名}/` サブフォルダに出力されます。

### 引数・オプション
| 引数 / オプション | デフォルト | 説明 |
| :--- | :--- | :--- |
| `pdf_paths` | （必須） | 解析する PDF ファイルのパス（1つ以上指定可） |
| `-o`, `--output` | `output` | 解析結果の出力先ディレクトリ |
| `-d`, `--device` | `auto` | 使用デバイス（`auto`, `cuda`, `mps`, `cpu`） |

## ディレクトリ構成
```text
output/                 # 解析結果（JSON・画像）の出力先
  └─ {PDF名}/           # 各PDFごとのサブフォルダ
      ├─ {PDF名}_page_{N}_results.json
      ├─ {PDF名}_page_{N}_ocr_vis.png
      └─ {PDF名}_page_{N}_layout_vis.png
main.py                 # メインスクリプト
requirements.txt        # 依存パッケージ一覧
```

## 出力ファイル例
- `{PDF名}_page_{N}_results.json` : ページごとの解析結果（構造化データ）
- `{PDF名}_page_{N}_ocr_vis.png`   : OCR結果の可視化画像
- `{PDF名}_page_{N}_layout_vis.png`: レイアウト構造の可視化画像

