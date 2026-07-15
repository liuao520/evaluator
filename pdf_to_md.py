import os
import fitz  # PyMuPDF
from typing import Optional


def convert_pdfs_to_md(input_dir: str, output_dir: Optional[str] = None):
    """
    批量将目录下的所有 PDF 文件转换为 Markdown 文件。

    参数：
        input_dir: 输入 PDF 文件夹路径
        output_dir: 输出 MD 文件夹路径（默认与输入同级目录）
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    if output_dir is None:
        output_dir = os.path.join(input_dir, "converted_md")

    os.makedirs(output_dir, exist_ok=True)

    pdf_files = [f for f in os.listdir(input_dir) if f.lower().endswith(".pdf")]
    print(f"📄 共发现 {len(pdf_files)} 个 PDF 文件，开始转换...\n")

    for idx, pdf_name in enumerate(pdf_files, 1):
        pdf_path = os.path.join(input_dir, pdf_name)
        md_name = os.path.splitext(pdf_name)[0] + ".md"
        md_path = os.path.join(output_dir, md_name)

        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()

            doc.close()

            if not text.strip():
                print(f"[{idx}] ⚠️ 内容为空，跳过：{pdf_name}")
                continue

            with open(md_path, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"[{idx}] ✅ 转换成功：{pdf_name} → {md_name}")

        except Exception as e:
            print(f"[{idx}] ❌ 处理失败：{pdf_name}，错误：{e}")

    print("\n🎉 所有 PDF 转换任务完成。")

if __name__ == "__main__":
    input_folder = r"D:\qingbo_project\在线行业VS在线深度\在线版项目申报书"
    convert_pdfs_to_md(input_folder,"7_17_项目报告/7_18_md_大纲/pdf_to_md")
