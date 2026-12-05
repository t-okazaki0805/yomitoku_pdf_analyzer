import argparse
import asyncio
from pathlib import Path
from typing import Annotated, Any, Final, Sequence, TypedDict
import torch
from PIL import Image
from yomitoku import DocumentAnalyzer
from yomitoku.data.functions import load_pdf

DEFAULT_OUTPUT_DIR: Final[Path] = Path("output")


class CliArgs(TypedDict):
    """CLI引数の構造を型安全に定義（TypedDictとAnnotatedで静的解析を強化）"""

    pdf_paths: Annotated[list[Path], "解析対象のPDFファイルパス一覧"]
    output_dir: Annotated[Path, "解析結果の出力先ディレクトリ"]
    device: Annotated[str, "推論に使用するデバイス"]


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI引数パーサーを構築（パーサー定義の責務を分離）"""
    parser = argparse.ArgumentParser(description="指定したPDFファイルを1枚ずつ解析します。")
    parser.add_argument(
        "pdf_paths",
        nargs="+",
        type=Path,
        help="解析するPDFファイルのパス（1枚から複数指定まで対応）",
    )
    parser.add_argument(
        "-o", "--output", dest="output_dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"出力先ディレクトリ（デフォルト: {DEFAULT_OUTPUT_DIR}）",
    )
    parser.add_argument(
        "-d", "--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
        help="使用デバイス（デフォルト: auto、CUDA → MPS → CPU の順で自動判定）",
    )
    return parser


def parse_args() -> CliArgs:
    """コマンドライン引数を解析してCliArgsへ変換（パースと型変換のみを担当）"""
    parsed_args = build_arg_parser().parse_args()
    return {
        "pdf_paths": parsed_args.pdf_paths,
        "output_dir": parsed_args.output_dir,
        "device": parsed_args.device,
    }


def resolve_inference_device(requested_device: str) -> str:
    """推論デバイスを解決（match-caseでCUDA→MPS→CPUの優先順位を簡潔化）"""
    match requested_device:
        case "auto" if torch.cuda.is_available():
            return "cuda"
        case "auto" if torch.backends.mps.is_available():
            return "mps"
        case "auto":
            return "cpu"
        case _:
            return requested_device


def validate_pdf_file(pdf_path: Path) -> Path | None:
    """単一PDFファイルを検証（match-caseでディレクトリ除外と拡張子検査を明示）"""
    match pdf_path:
        case candidate if candidate.is_file() and candidate.suffix.lower() == ".pdf":
            return candidate
        case candidate if candidate.is_dir():
            print(f"警告: ディレクトリは指定できません ({pdf_path=})")
            return None
        case _:
            print(f"警告: 有効なPDFファイルが見つかりません ({pdf_path=})")
            return None


def collect_valid_pdf_files(pdf_paths: Sequence[Path]) -> list[Path]:
    """有効なPDFファイル一覧を生成（map/filter/dict.fromkeysのパイプラインで重複排除）"""
    return list(dict.fromkeys(filter(None, map(validate_pdf_file, pdf_paths))))


def save_visualization_image(visualization: Any, output_path: Path) -> None:
    """可視化画像を保存（Pillow標準機能活用）"""
    # hasattrでPillow/ndarray両対応
    (
        visualization.save(output_path)
        if hasattr(visualization, "save")
        else Image.fromarray(visualization).save(output_path)
    )


def create_analyzer(requested_device: str) -> DocumentAnalyzer:
    """推論デバイスを解決してDocumentAnalyzerを初期化（初期化責務を分離）"""
    inference_device: str = resolve_inference_device(requested_device)
    print(f"推論デバイス: {inference_device=}")
    return DocumentAnalyzer(visualize=True, device=inference_device)


def save_page_visualizations(
    ocr_visualization: Any,
    layout_visualization: Any,
    file_prefix: str,
    page_output_dir: Path,
) -> None:
    """1ページ分の可視化画像を保存（可視化画像保存のみを担当）"""
    for suffix, visualization in (
        ("ocr_vis", ocr_visualization),
        ("layout_vis", layout_visualization),
    ):
        if visualization is None:
            continue
        save_visualization_image(visualization, page_output_dir / f"{file_prefix}_{suffix}.png")


def save_page_json(
    page_image: Any, analysis_result: Any, file_prefix: str, page_output_dir: Path
) -> None:
    """1ページ分の解析結果JSONを保存（JSON出力のみを担当）"""
    analysis_result.to_json(page_output_dir / f"{file_prefix}_results.json", img=page_image)


def save_page_outputs(
    page_image: Any,
    analysis_result: Any,
    ocr_visualization: Any,
    layout_visualization: Any,
    file_prefix: str,
    page_output_dir: Path,
) -> None:
    """1ページ分の出力処理を統括（画像保存とJSON保存のオーケストレーション）"""
    save_page_visualizations(ocr_visualization, layout_visualization, file_prefix, page_output_dir)
    save_page_json(page_image, analysis_result, file_prefix, page_output_dir)


async def analyze_page_image(
    page_image: Any, file_prefix: str, page_output_dir: Path, analyzer: DocumentAnalyzer
) -> None:
    """画像1枚を解析し、保存処理へ渡す（推論オーケストレーションのみを担当）"""
    analysis_result, ocr_visualization, layout_visualization = await analyzer.run(img=page_image)
    save_page_outputs(
        page_image,
        analysis_result,
        ocr_visualization,
        layout_visualization,
        file_prefix,
        page_output_dir,
    )


async def analyze_pdf_document(
    pdf_file: Path, output_dir: Path, analyzer: DocumentAnalyzer
) -> None:
    """PDF1ファイルを画像ごとに処理（25行以内関数化）"""
    pdf_stem: str = pdf_file.stem
    print(f"\n=== {pdf_stem=} を処理中 ===")
    page_images: Sequence[Any] = load_pdf(str(pdf_file))
    pdf_output_dir: Path = output_dir / pdf_stem
    pdf_output_dir.mkdir(parents=True, exist_ok=True)
    for page_number, page_image in enumerate(page_images, start=1):
        await analyze_page_image(
            page_image, f"{pdf_stem}_page_{page_number}", pdf_output_dir, analyzer
        )


async def main() -> None:
    """メイン処理。CLI引数で指定されたPDFを読み込み、解析を実行する。"""
    cli_args: CliArgs = parse_args()
    if not (pdf_files := collect_valid_pdf_files(cli_args["pdf_paths"])):
        print("処理対象のPDFファイルがありません。")
        return

    output_dir: Path = cli_args["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    analyzer: DocumentAnalyzer = create_analyzer(cli_args["device"])
    for pdf_file in pdf_files:
        await analyze_pdf_document(pdf_file, output_dir, analyzer)

if __name__ == "__main__":
    asyncio.run(main())
