from pypdf import PdfReader
r = PdfReader(r'c:\Users\jawad\OneDrive\Desktop\gulzarsoft_task\GulzarSoft_Employee_Evaluation_Task.pdf')
for i, page in enumerate(r.pages):
    print(f"=== PAGE {i+1} ===")
    print(page.extract_text() or "(empty)")
    print()
