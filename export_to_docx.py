#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Экспорт главы 2 в формат DOCX с соблюдением правил оформления
"""

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE
import re

def setup_document():
    """Настройка документа согласно требованиям"""
    doc = Document()

    # Настройка полей страницы
    sections = doc.sections
    for section in sections:
        section.page_height = Cm(29.7)  # A4
        section.page_width = Cm(21.0)   # A4
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(1.5)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)

    return doc

def add_section_header(doc, text):
    """Добавить заголовок раздела (ГЛАВА)"""
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text.upper())
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    run.font.bold = True

    # Интервал после заголовка
    paragraph.paragraph_format.space_after = Pt(12)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

    return paragraph

def add_subsection_header(doc, text):
    """Добавить заголовок подраздела"""
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    run.font.bold = True

    # Отступ первой строки
    paragraph.paragraph_format.first_line_indent = Cm(1.25)
    paragraph.paragraph_format.space_after = Pt(12)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

    return paragraph

def add_normal_paragraph(doc, text):
    """Добавить обычный абзац"""
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = paragraph.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(14)

    # Настройка абзаца
    paragraph.paragraph_format.first_line_indent = Cm(1.25)
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_after = Pt(0)

    return paragraph

def add_figure_caption(doc, text):
    """Добавить подпись к рисунку"""
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.font.bold = True

    paragraph.paragraph_format.space_before = Pt(12)
    paragraph.paragraph_format.space_after = Pt(12)

    return paragraph

def add_table_from_markdown(doc, lines, start_idx):
    """Добавить таблицу из markdown формата"""
    # Найти все строки таблицы
    table_lines = []
    i = start_idx
    while i < len(lines) and '|' in lines[i]:
        table_lines.append(lines[i])
        i += 1

    if len(table_lines) < 3:  # Минимум: заголовок, разделитель, одна строка данных
        return i

    # Парсинг таблицы
    rows = []
    for line in table_lines:
        if '---' in line:  # Пропускаем разделитель
            continue
        cells = [cell.strip() for cell in line.split('|')[1:-1]]  # Убираем пустые элементы по краям
        if cells:
            rows.append(cells)

    if not rows:
        return i

    # Создание таблицы в документе
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = 'Table Grid'

    # Заполнение таблицы
    for row_idx, row_data in enumerate(rows):
        for col_idx, cell_data in enumerate(row_data):
            cell = table.rows[row_idx].cells[col_idx]
            paragraph = cell.paragraphs[0]
            run = paragraph.add_run(cell_data)
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)

            # Заголовок таблицы жирным
            if row_idx == 0:
                run.font.bold = True
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Добавить пустую строку после таблицы
    doc.add_paragraph()

    return i

def process_markdown_file(md_file, output_file):
    """Обработка markdown файла и создание docx"""
    doc = setup_document()

    with open(md_file, 'r', encoding='utf-8') as f:
        content = f.read()

    lines = content.split('\n')
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        # Пропускаем пустые строки
        if not line:
            i += 1
            continue

        # Заголовок главы (# ГЛАВА)
        if line.startswith('# ГЛАВА'):
            text = line.replace('# ', '')
            add_section_header(doc, text)
            i += 1
            continue

        # Заголовок раздела (## 2.1, ## 2.2 и т.д.)
        if line.startswith('## '):
            text = line.replace('## ', '')
            add_subsection_header(doc, text)
            i += 1
            continue

        # Таблица (начинается с **Таблица)
        if line.startswith('**Таблица'):
            # Добавляем заголовок таблицы
            table_title = line.replace('**', '').strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(table_title)
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)
            run.font.bold = True
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            i += 1
            # Пропускаем пустую строку
            if i < len(lines) and not lines[i].strip():
                i += 1
            # Обрабатываем таблицу
            i = add_table_from_markdown(doc, lines, i)
            continue

        # Подпись к рисунку
        if line.startswith('![Рисунок'):
            # Извлекаем текст подписи
            match = re.match(r'!\[(.*?)\]', line)
            if match:
                caption = match.group(1)
                add_figure_caption(doc, caption)
            i += 1
            continue

        # Пропускаем строки с [МЕСТО ДЛЯ СКРИНШОТА]
        if line.startswith('**[МЕСТО ДЛЯ СКРИНШОТА'):
            i += 1
            continue

        # Обычный текст
        if line and not line.startswith('#') and not line.startswith('!') and not line.startswith('|'):
            add_normal_paragraph(doc, line)

        i += 1

    # Сохранение документа
    doc.save(output_file)
    print(f"Документ сохранен: {output_file}")

if __name__ == '__main__':
    input_file = 'CHAPTER_2.md'
    output_file = 'ГЛАВА_2.docx'

    try:
        process_markdown_file(input_file, output_file)
        print("Экспорт завершен успешно!")
    except Exception as e:
        print(f"Ошибка при экспорте: {e}")
        import traceback
        traceback.print_exc()
