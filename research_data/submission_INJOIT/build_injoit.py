
from pathlib import Path
from copy import deepcopy
import csv
from io import BytesIO
import re
from zipfile import ZipFile
from lxml import etree

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

base = Path(r'C:\Users\nbnet\Desktop\dev\Dataset\research_data')
work = Path(r'C:\Users\nbnet\Desktop\dev\Dataset\research_data\submission_INJOIT')
out = Path(r'C:\Users\nbnet\Desktop\dev\Dataset\research_data\submission_INJOIT')
template = work/'injoit_template_rus.docx'
doc = Document(template)
note_anchor = deepcopy(doc.paragraphs[0]._p)
doc._body.clear_content()
doc._body._body.insert(0,note_anchor)
doc.core_properties.title = "Экспериментальная оценка локального инференса компактных языковых моделей при ограничениях видеопамяти"
doc.core_properties.author = 'Д. Е. Анисимов, Г. В. Десятков, Е. А. Степанов, А. В. Щербинин'
doc.core_properties.subject = 'Экспериментальная оценка локального инференса'
doc.core_properties.comments = ''
doc.core_properties.keywords = 'локальный инференс, квантование, GGUF, KV-кэш, QLoRA'
doc.core_properties.last_modified_by = ''
ru = (work/'injoit_ru.txt').read_text(encoding="utf-8-sig")
en_abstract = (
    "We measured request latency, resident GPU memory, and task outcomes on an NVIDIA Tesla T4 "
    "with llama.cpp b12125 under strict GPU memory budgets. The experiments cover weight "
    "quantization, layer placement, key–value cache formats, export after adaptation, and input "
    "compression. Qwen2.5-3B-Q4_K_M occupied 2,117 MiB, decoded at 67.03 tokens per second, and "
    "passed 14 of 20 functional tasks. For Qwen2.5-7B-Q4_K_M, keeping 22 of 28 transformer "
    "layers on the GPU reduced decode throughput from 33.29 to 5.57 tokens per second. On "
    "RuSentiTweet, the Q4_K_M GGUF export of Qwen2.5-3B after QLoRA reached 0.8024 accuracy and "
    "0.7937 Macro-F1. In a separate extraction experiment on 12 synthetic documents with "
    "Qwen2.5-7B-Q2_K weights fixed, changing the cache from q4_0 to f16 raised exact matches "
    "from 0 to 11 and resident memory by 156 MiB; an extraction counted only when its node "
    "identifier and both numerical fields matched within stated tolerances. Adding input "
    "compression reduced request latency in two paired comparisons while lowering exact matches "
    "from 10 to 2 and from 11 to 0. These measurements describe the tested hardware, "
    "configurations, and diagnostic samples; aggregate tables and scripts are provided in the "
    "accompanying archive."
)
assert 180<=len(en_abstract.split())<=200,len(en_abstract.split())

def marked(p, label, content):
    r=p.add_run(label + ' — ')
    r.bold=True
    r.italic=True
    p.add_run(content)
    return p

def heading(s,n):
    p=doc.add_paragraph(s,style=f'Heading {n}')
    suppress_list_number(p)
    p.paragraph_format.keep_with_next=True
    return p

def suppress_list_number(paragraph):
    props=paragraph._p.get_or_add_pPr()
    props.get_or_add_numPr().get_or_add_numId().val=0

def plain_ref(s):
    return s.replace(chr(96),'').replace('*','')

def references(source, header, title, page_break=False):
    refs=source.read_text(encoding='utf-8').split(header,1)[-1]
    matches=re.findall(r'^(\d+)\.\s+(.*)',refs,flags=re.M)
    assert [int(n) for n,_ in matches]==list(range(1,26))
    heading(title,1).paragraph_format.page_break_before=page_break
    for n,r in matches:
        p=doc.add_paragraph(f'[{n}] {plain_ref(r)}',style='References')
        suppress_list_number(p)
        p.paragraph_format.keep_together=True

def caption(s, keep_next=False):
    p=doc.add_paragraph(s,style='Figure Caption')
    p.paragraph_format.keep_with_next=keep_next
    return p

def nums(s,pretty=False):
    return s.replace('.',',') if pretty else s

def quant_table():
    caption('Таблица I. Основные конфигурации серии A (квантование весов)',True)
    caption('Table I. Selected Series A configurations (weight quantization)',True)
    selected = [
        ('Qwen2.5-3B', 'Q8_0', 'Qwen2.5-3B Q8_0'),
        ('Qwen2.5-3B', 'Q4_K_M', 'Qwen2.5-3B Q4_K_M'),
        ('Qwen2.5-3B', 'Q2_K', 'Qwen2.5-3B Q2_K'),
        ('Llama-3.2-3B', 'Q4_K_M', 'Llama-3.2-3B Q4_K_M'),
        ('Llama-3.2-3B', 'Q2_K', 'Llama-3.2-3B Q2_K'),
        ('Qwen2.5-7B', 'Q8_0', 'Qwen2.5-7B Q8_0'),
        ('Qwen2.5-7B', 'Q4_K_M', 'Qwen2.5-7B Q4_K_M'),
        ('Qwen2.5-7B', 'Q2_K', 'Qwen2.5-7B Q2_K'),
        ('Qwen3.5-9B', 'Q4_K_M', 'Qwen3.5-9B Q4_K_M'),
        ('Qwen3.5-9B', 'UD-Q2_K_XL', 'Qwen3.5-9B Q2_K_XL'),
    ]
    with (base/'csv/quantization_bench_master.csv').open(encoding='utf-8-sig',newline='') as f:
        lookup={(r['Model'],r['Quant']): r for r in csv.DictReader(f)}
    items=[['Модель / формат','МиБ','PPL','g64','Тесты']]
    for m,q,label in selected:
        r=lookup[(m,q)]
        mib=f"{int(r['VRAM_Used_MiB']):,}".replace(',','\u00a0')
        ppl=nums(f"{float(r['WikiText2_PPL']):.2f}",True)
        g64=nums(f"{float(r['Gen64_tps']):.2f}",True)
        passed=f"{r['Tasks_Passed_NoThink_Audited']}/{r['Tasks_Total']}"
        items.append([label,mib,ppl,g64,passed])
    data_table(items,[3.25,1.15,1.25,1.30,1.25],0,keep_together=True)
    caption('МиБ — занятая VRAM; PPL — перплексия WikiText-2; g64 — скорость декодирования (ток/с); Тесты — пройденные из 20 заданий.')

def memory_table():
    caption('Таблица II. Занятая видеопамять в серии B2 при -c 8192',True)
    caption('Table II. GPU memory use in Series B2 at -c 8192',True)
    formats=('f16','q8_0','q4_0')
    with (base/'csv/vram_footprints.csv').open(encoding='utf-8-sig',newline='') as f:
        memory={(row['Model'],row['KV_Type']): row['VRAM_Used_MiB'] for row in csv.DictReader(f)
                if row['Ctx']=='8192' and row['Loaded']=='True' and row['KV_Type'] in formats}
    items=[['Модель','f16','q8_0','q4_0']]
    for name in ('Llama-3.2-3B','Qwen2.5-3B','Qwen2.5-7B','Qwen3.5-9B'):
        sizes=[f'{int(memory[name+"-Q4_K_M",fmt]):,}'.replace(',', '\u00a0') for fmt in formats]
        items.append([name,*sizes])
    data_table(items,[3.55,1.55,1.55,1.55],0,keep_together=True)
    caption('Веса Q4_K_M для всех строк. Значения приведены в МиБ.')

def ft_gguf_table():
    caption('Таблица III. Экспорт моделей после дообучения на RuSentiTweet в GGUF (серия C)',True)
    caption('Table III. GGUF export after RuSentiTweet adaptation (Series C)',True)
    short_labels={
        'Qwen2.5-0.5B-LoRA_F16': '0.5B LoRA F16',
        'Qwen2.5-0.5B-LoRA_Q8_0': '0.5B LoRA Q8_0',
        'Qwen2.5-0.5B-LoRA_Q4_K_M': '0.5B LoRA Q4_K_M',
        'Qwen2.5-0.5B-LoRA_Q3_K_M': '0.5B LoRA Q3_K_M',
        'Qwen2.5-0.5B-LoRA_Q2_K': '0.5B LoRA Q2_K',
        'Qwen2.5-1.5B-QLoRA_Q4_K_M': '1.5B QLoRA Q4_K_M',
        'Qwen2.5-1.5B-QLoRA_Q2_K': '1.5B QLoRA Q2_K',
        'Qwen2.5-3B-QLoRA_Q4_K_M': '3B QLoRA Q4_K_M',
        'Qwen2.5-3B-QLoRA_Q2_K': '3B QLoRA Q2_K',
    }
    with (base/'csv/gguf_after_ft.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    items=[['Модель / формат','МиБ','Acc','F1','Unk']]
    for r in rows:
        mib=f"{int(r['VRAM_MiB']):,}".replace(',','\u00a0')
        acc=nums(f"{float(r['Accuracy']):.4f}",True)
        f1=nums(f"{float(r['Macro_F1']):.4f}",True)
        unk=r['Unknown_Preds']
        items.append([short_labels[r['Label']],mib,acc,f1,unk])
    data_table(items,[3.20,1.15,1.35,1.35,1.15],0,keep_together=True)
    caption('Все модели семейства Qwen2.5-Instruct, тест RuSentiTweet (n = 2 211). Unk — нераспознанные ответы и исключения.')

def native_table():
    caption('Таблица IV. Результаты извлечения по 12 синтетическим документам (серия E)',True)
    caption('Table IV. Extraction results on 12 synthetic documents (Series E)',True)
    with (base/'csv/e2e_edge_profiles.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    aliases=['7B Q4, f16, базовый','7B Q4, q8_0','7B Q4, q8_0, 3x',
             '7B Q2, q4_0','7B Q2, f16','7B Q2, f16, 3x','Qwen 3B Q4, q4_0',
             'Llama 3B Q4, q4_0','Qwen 9B Q4, q4_0','7B Q4, f16, -ngl 16']
    items=[['№','Профиль','МиБ','JSON','Точно','E2E, с']]
    for i, (row,short_name) in enumerate(zip(rows,aliases,strict=True),1):
        mib,jvalid,exact,ms=(row[k] for k in ('VRAM_Used_MiB','JSON_Valid_Rate','Exact_Match_Count','Avg_E2E_ms'))
        items.append([str(i),short_name,mib,nums(f'{float(jvalid):.3f}',True),exact,nums(f'{float(ms)/1000:.3f}',True)])
    data_table(items,[0.80,2.50,1.12,1.18,1.25,1.50],1,keep_together=True)
    caption('Q4 — Q4_K_M, Q2 — Q2_K. JSON — доля прохождения проверки JSON. Точно — число полных совпадений; E2E — среднее полное время запроса, округлённое до 0,001 с.')

def data_table(items,widths,text_col,keep_together=False):
    table=doc.add_table(rows=0,cols=len(widths))
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        border = OxmlElement(f'w:{edge}')
        border.set(qn('w:val'), 'single')
        border.set(qn('w:sz'), '4')
        border.set(qn('w:color'), 'AAAAAA')
        borders.append(border)
    table._tbl.tblPr.append(borders)
    table.autofit=False
    for col,w in zip(table.columns,widths):
        col.width=Cm(w)
    for i,vals in enumerate(items):
        row=table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if i==0: row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for j,(c,v) in enumerate(zip(row.cells,vals,strict=True)):
            p=c.paragraphs[0]
            p.paragraph_format.space_before=Pt(1)
            p.paragraph_format.space_after=Pt(1)
            p.paragraph_format.line_spacing=1
            if j != text_col: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            r=p.add_run(v)
            r.font.name='Times New Roman'
            r.font.size=Pt(8)
            r.bold=(i==0)
            if i==0:
                shade=OxmlElement('w:shd')
                shade.set(qn('w:fill'),'F1F1F1')
                c._tc.get_or_add_tcPr().append(shade)

def plot_figure():
    p=doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(work/'injoit_offloading.png'),width=Cm(8.15))
    caption('Рис. 1. Декодирование Qwen2.5-7B-Q4_K_M при изменении -ngl в серии B1',True)
    caption('Fig. 1. Qwen2.5-7B-Q4_K_M decode throughput versus -ngl in Series B1')

def plot_figure_c():
    p=doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(work/'injoit_series_c_gguf.png'),width=Cm(8.15))
    caption('Рис. 2. Macro-F1 на RuSentiTweet после экспорта LoRA/QLoRA в GGUF (серия C)',True)
    caption('Fig. 2. RuSentiTweet Macro-F1 after LoRA/QLoRA export to GGUF (Series C)')

def plot_figure_d1():
    p=doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(work/'injoit_series_d1_compression.png'),width=Cm(8.15))
    caption('Рис. 3. Доля совпадений QA при сжатии входа LLMLingua-2 (серия D1)',True)
    caption('Fig. 3. QA substring hit rate under LLMLingua-2 input compression (Series D1)')

for line in ru.splitlines():
    line=line.strip()
    if not line: continue
    if line.startswith('# '):
        doc.add_paragraph(line[2:],style='Title')
        doc.add_paragraph('Д. Е. Анисимов, Г. В. Десятков, Е. А. Степанов, А. В. Щербинин',style='Authors')
    elif line.startswith('## '):
        heading(line[3:],1)
    elif line.startswith('### '): heading(line[4:],2)
    elif line.startswith('@figure_b'): plot_figure()
    elif line.startswith('@figure_c'): plot_figure_c()
    elif line.startswith('@figure_d1'): plot_figure_d1()
    elif line.startswith('@table_a'): quant_table()
    elif line.startswith('@table_b'): memory_table()
    elif line.startswith('@table_c'): ft_gguf_table()
    elif line.startswith('@table_e'): native_table()
    elif line.startswith('@'):
        tag,s=line.split(' ',1)
        title,body=s.split(' — ',1)
        if tag in ('@abstract','@keywords'):
            marked(doc.add_paragraph(style='Abstract' if tag=='@abstract' else 'IndexTerms'),title,body)
        else:
            marked(doc.add_paragraph(style='Text'),title,body)
    else:
        p=doc.add_paragraph(line,style='Text')
        p.paragraph_format.widow_control=True
        p.paragraph_format.space_after=Pt(4)

references(work/'manuscript_ru_gost.md','## Список использованных источников','Библиография',page_break=False)
doc.add_page_break()
doc.add_paragraph('Experimental Evaluation of Local Inference for Compact Language Models under GPU Memory Constraints',style='Title')
doc.add_paragraph('Danil Anisimov, Grigory Desyatkov, Egor Stepanov, Anton Shcherbinin',style='Authors')
p=doc.add_paragraph(style='Text')
p.paragraph_format.first_line_indent=Pt(0)
p.paragraph_format.space_after=Pt(4)
p.alignment=WD_ALIGN_PARAGRAPH.LEFT
r_aff=p.add_run('Ural Federal University, Yekaterinburg, Russia. Corresponding author: qsxft.net@gmail.com')
r_aff.italic=True
r_aff.font.size=Pt(8.5)
marked(doc.add_paragraph(style='Abstract'),'Abstract',en_abstract)
marked(doc.add_paragraph(style='IndexTerms'),'Keywords','GGUF, KV cache, local inference, QLoRA, quantization, structured extraction.')
references(work/'manuscript_en_mdpi.md','## References','References')
blob=BytesIO()
doc.save(blob)
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
footnote_contact='Д. Е. Анисимов, Г. В. Десятков, Е. А. Степанов и А. В. Щербинин — Институт радиоэлектроники и информационных технологий — РТФ, Уральский федеральный университет, Екатеринбург, Россия. Контактный автор — Д. Е. Анисимов (qsxft.net@gmail.com).'
with ZipFile(blob) as contents, ZipFile(out/'Manuscript_RU_INJOIT_final.docx','w') as final:
    for folder in contents.infolist():
        data=contents.read(folder.filename)
        if folder.filename=='word/footnotes.xml':
            root=etree.fromstring(data)
            note=root.xpath('./w:footnote[@w:id="1"]',namespaces=ns)[0]
            paragraph=note[0]
            for node in list(note)[1:]: note.remove(node)
            for node in list(paragraph):
                if node.tag!=qn('w:pPr'): paragraph.remove(node)
            run=etree.SubElement(paragraph,qn('w:r'))
            etree.SubElement(run,qn('w:t')).text=footnote_contact
            for other in root.xpath('./w:footnote[@w:id="2"]',namespaces=ns): root.remove(other)
            data=etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        final.writestr(folder,data)
print('English abstract words',len(en_abstract.split()))



