package qupath.ext.template.utils;

import be.quodlibet.boxable.BaseTable;
import be.quodlibet.boxable.Cell;
import be.quodlibet.boxable.HorizontalAlignment;
import be.quodlibet.boxable.Row;
import be.quodlibet.boxable.VerticalAlignment;
import be.quodlibet.boxable.line.LineStyle;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.font.PDFont;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import qupath.ext.template.classes.PatchResult;

import java.awt.Color;
import java.io.File;
import java.io.IOException;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class PdfReportUtils {

    private static final String[] CATEGORY_ORDER = {
            "Viable Tumor", "Fibrosis", "Necrosis", "Hemorrhage"
    };

    // Column widths as percentages of the table width; must sum to 100.
    private static final float COL_CATEGORY = 45f;
    private static final float COL_PERCENTAGE = 25f;
    private static final float COL_AREA = 30f;

    // PDFBox 3.x removed the PDType1Font.TIMES_ROMAN / TIMES_BOLD static constants;
    // standard fonts are now built via Standard14Fonts.FontName instead.
    // A serif face keeps the report visually close to a LaTeX document.
    private static final PDFont SERIF = new PDType1Font(Standard14Fonts.FontName.TIMES_ROMAN);
    private static final PDFont SERIF_BOLD = new PDType1Font(Standard14Fonts.FontName.TIMES_BOLD);

    // LaTeX "booktabs"-style rules: heavy rules at the top and bottom of the table,
    // a light rule under the header and above the totals row; no vertical lines.
    private static final LineStyle RULE_HEAVY = new LineStyle(Color.BLACK, 1.2f);
    private static final LineStyle RULE_LIGHT = new LineStyle(Color.BLACK, 0.6f);

    /**
     * Draws a block of left-aligned lines starting at (x, startY), stepping down
     * by {@code leading} points per line.
     *
     * @return the y-coordinate of the last line actually drawn, so the caller can
     *         continue laying out content below it without guessing.
     */
    private static float drawLines(PDPageContentStream contentStream, PDFont font, float fontSize,
            float x, float startY, float leading, List<String> lines) throws IOException {
        contentStream.beginText();
        contentStream.setFont(font, fontSize);
        contentStream.newLineAtOffset(x, startY);
        for (int i = 0; i < lines.size(); i++) {
            if (i > 0) {
                contentStream.newLineAtOffset(0, -leading);
            }
            contentStream.showText(lines.get(i));
        }
        contentStream.endText();

        return startY - leading * (lines.size() - 1);
    }

    /**
     * Adds a booktabs-style cell: no vertical borders, and only the given
     * top/bottom rules (null = no rule). Text may contain Boxable inline markup
     * such as {@code <sup>2</sup>}.
     */
    private static Cell<PDPage> addCell(Row<PDPage> row, String text, float widthPct,
            HorizontalAlignment align, boolean bold, LineStyle top, LineStyle bottom) {
        Cell<PDPage> cell = row.createCell(widthPct, text == null ? "" : text);
        cell.setFont(bold ? SERIF_BOLD : SERIF);
        cell.setFontSize(12);
        cell.setAlign(align);
        cell.setValign(VerticalAlignment.MIDDLE);
        cell.setLeftBorderStyle(null);
        cell.setRightBorderStyle(null);
        cell.setTopBorderStyle(top);
        cell.setBottomBorderStyle(bottom);
        return cell;
    }

    /** Area text with a true superscript: "12.34 mm<sup>2</sup>". */
    private static String formatArea(double areaMm2) {
        return String.format("%.2f mm<sup>2</sup>", areaMm2);
    }

    public static void generateReport(File saveFile, String imageName, PatchResult result,
            Map<String, Double> areasByClassMm2) throws IOException {
        try (PDDocument document = new PDDocument()) {
            PDPage page = new PDPage();
            document.addPage(page);

            float margin = 50;
            float leading = 20;
            float pageWidth = page.getMediaBox().getWidth();
            float pageHeight = page.getMediaBox().getHeight();
            float tableWidth = pageWidth - 2 * margin;
            float yPosition = pageHeight - margin;

            boolean areasAvailable = !areasByClassMm2.isEmpty();

            // 1-3. Title, metadata, "Results:" header — drawn directly, same as before.
            try (PDPageContentStream contentStream = new PDPageContentStream(document, page)) {

                // contentStream.beginText();
                // contentStream.setFont(SERIF_BOLD, 20);
                // contentStream.newLineAtOffset(margin, yPosition);
                // contentStream.showText("Hepatocellular Carcinoma Report");
                // contentStream.endText();

                // yPosition -= 40;

                // DateTimeFormatter dtf = DateTimeFormatter.ofPattern("yyyy/MM/dd HH:mm:ss");
                // yPosition = drawLines(contentStream, SERIF, 12, margin, yPosition, leading, List.of(
                //         "Image Name: " + imageName,
                //         "Generated On: " + dtf.format(LocalDateTime.now())));

                // yPosition -= 40;

                contentStream.beginText();
                contentStream.setFont(SERIF_BOLD, 14);
                contentStream.newLineAtOffset(margin, yPosition);
                contentStream.showText("Results:");
                contentStream.endText();

                yPosition -= 30;

                if (!areasAvailable) {
                    yPosition = drawLines(contentStream, SERIF, 10, margin, yPosition, leading,
                            List.of("(Area data unavailable - image not calibrated in microns.)"));
                    yPosition -= 15;
                }
            }
            // The text content stream must be closed before BaseTable opens its own below.

            // 4. Build combined Category / Percentage / Area rows.
            Map<String, Double> percentByCategory = new LinkedHashMap<>();
            percentByCategory.put("Viable Tumor", result.viablePct());
            percentByCategory.put("Fibrosis", result.fibrosisPct());
            percentByCategory.put("Necrosis", result.necrosisPct());
            percentByCategory.put("Hemorrhage", result.hemPct());
            percentByCategory.put("Dying", result.dyingPct());

            List<String[]> rows = new ArrayList<>();
            double percentTotal = 0;
            double areaTotal = 0;

            for (String category : CATEGORY_ORDER) {
                double pct = percentByCategory.get(category);
                percentTotal += pct;

                Double area = areasByClassMm2.get(category);
                String areaText = !areasAvailable ? "N/A" : formatArea(area);
                if (areasAvailable) {
                    areaTotal += area;
                }

                rows.add(new String[] { category, String.format("%.2f%%", pct * 100), areaText });
            }

            String[] totalRow = new String[] {
                    "Total",
                    String.format("%.2f%%", percentTotal * 100),
                    areasAvailable ? formatArea(areaTotal) : "N/A"
            };

            // 5. Table, via Boxable.
            BaseTable table = new BaseTable(
                    yPosition,              // top of table on the current page
                    pageHeight - margin,    // top of table if it spills onto a new page
                    margin,                 // bottom margin (triggers a page break)
                    tableWidth,
                    margin,                 // left x-position
                    document,
                    page,
                    true,   // draw borders
                    true);  // let Boxable manage its own content stream

            // \toprule / header / \midrule
            Row<PDPage> headerRow = table.createRow(24f);
            addCell(headerRow, "Category", COL_CATEGORY, HorizontalAlignment.LEFT, true, RULE_HEAVY, RULE_LIGHT);
            addCell(headerRow, "Percentage", COL_PERCENTAGE, HorizontalAlignment.RIGHT, true, RULE_HEAVY, RULE_LIGHT);
            addCell(headerRow, "Area", COL_AREA, HorizontalAlignment.RIGHT, true, RULE_HEAVY, RULE_LIGHT);
            table.setHeader(headerRow);

            // Body rows: no rules at all.
            for (String[] r : rows) {
                Row<PDPage> row = table.createRow(22f);
                addCell(row, r[0], COL_CATEGORY, HorizontalAlignment.LEFT, false, null, null);
                addCell(row, r[1], COL_PERCENTAGE, HorizontalAlignment.RIGHT, false, null, null);
                addCell(row, r[2], COL_AREA, HorizontalAlignment.RIGHT, false, null, null);
            }

            // \midrule / totals / \bottomrule
            Row<PDPage> totalRowBox = table.createRow(24f);
            addCell(totalRowBox, totalRow[0], COL_CATEGORY, HorizontalAlignment.LEFT, true, RULE_LIGHT, RULE_HEAVY);
            addCell(totalRowBox, totalRow[1], COL_PERCENTAGE, HorizontalAlignment.RIGHT, true, RULE_LIGHT, RULE_HEAVY);
            addCell(totalRowBox, totalRow[2], COL_AREA, HorizontalAlignment.RIGHT, true, RULE_LIGHT, RULE_HEAVY);

            table.draw();

            document.save(saveFile);
        }
    }
}