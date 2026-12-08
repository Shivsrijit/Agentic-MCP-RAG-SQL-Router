# Generates the three 2-page E-Commerce Operations policy PDFs using ReportLab.
# Run via: `python -m backend.scripts.make_sample_pdfs`

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


@dataclass(frozen=True)
class PdfSection:
    heading: str
    paragraphs: list[str]


@dataclass(frozen=True)
class SamplePdfSpec:
    filename: str
    title: str
    policy_code: str
    page1: list[PdfSection]
    page2: list[PdfSection]


SAMPLE_PDFS: list[SamplePdfSpec] = [
    SamplePdfSpec(
        filename="Return_and_Refund_Policy.pdf",
        title="Enterprise Return and Refund Policy",
        policy_code="POL-RET-14",
        page1=[
            PdfSection(
                heading="1. Policy Scope and Return Windows (POL-RET-14)",
                paragraphs=[
                    "Policy Code: POL-RET-14 (Effective FY 2026). This policy governs all customer "
                    "returns and refund requests across Electronics, Apparel, and Home categories.",
                    "Electronics Return Policy: All Electronics items must be returned unopened in "
                    "their original factory-sealed packaging within 14 days of delivery for Standard "
                    "and Silver tier customers. Gold tier customers receive an extended 30 days of "
                    "delivery return window for unopened Electronics. Opened electronics are strictly "
                    "ineligible for standard return unless confirmed defective on arrival via L2 QA.",
                    "Apparel and Home Return Policy: Apparel and Home products may be returned within "
                    "30 days of delivery for Standard and Silver tier customers, and within 45 days "
                    "of delivery for Gold tier customers, provided tags are attached and items are unused.",
                ],
            ),
            PdfSection(
                heading="2. High-Value Refund Approval Rules",
                paragraphs=[
                    "Manager Approval Threshold: Any single refund exceeding $200.00 requires "
                    "explicit manager approval (manager_approved = true) prior to payout release. "
                    "Automated agent workflows must flag any refund over $200 lacking manager "
                    "sign-off as a compliance violation.",
                    "Compliance Audit Checklist: Operations auditors verify three criteria on every "
                    "refund: (a) product category condition (unopened for Electronics), (b) days "
                    "elapsed since delivery against customer tier window, and (c) manager approval "
                    "when refund_amount > $200.",
                ],
            ),
        ],
        page2=[
            PdfSection(
                heading="3. Refund Processing Timelines",
                paragraphs=[
                    "Once a return passes warehouse inspection or receives manager sign-off, refunds "
                    "are issued to the original payment method within 5 to 7 business days. Store "
                    "credit reimbursements post within 24 hours.",
                    "Partial refunds are permitted only when accessories are missing from Home or "
                    "Apparel bundles, subject to a 15% restocking deduction.",
                ],
            ),
            PdfSection(
                heading="4. Non-Returnable Exclusions",
                paragraphs=[
                    "The following items are excluded under POL-RET-14: final-sale clearance "
                    "merchandise, digital gift cards, personalized items, and any Electronics item "
                    "whose tamper-evident seal was broken by the customer.",
                    "Exceptions for manufacturing defects discovered after opening are handled under "
                    "Warranty and Escalation SOP (WAR-HW-12) rather than standard return rules.",
                ],
            ),
        ],
    ),
    SamplePdfSpec(
        filename="Shipping_and_SLA_Guidelines.pdf",
        title="Shipping and Delivery SLA Guidelines",
        policy_code="SLA-STD-57",
        page1=[
            PdfSection(
                heading="1. Standard and Tiered Shipping SLAs (SLA-STD-57)",
                paragraphs=[
                    "Policy Code: SLA-STD-57. Our fulfillment network commits to predictable transit "
                    "windows based on customer loyalty tier and destination region.",
                    "Standard Shipping: Standard tier orders ship via ground carrier with a "
                    "promised delivery window of 5 to 7 business days from order confirmation.",
                    "Silver and Gold Tier Benefits: Silver customers receive complimentary standard "
                    "shipping on orders over $50. Gold tier customers receive free 2-day express "
                    "shipping on all eligible catalog items with no minimum spend.",
                ],
            ),
            PdfSection(
                heading="2. Late-Delivery Compensation Tiers",
                paragraphs=[
                    "If a confirmed shipment misses its SLA-STD-57 delivery commitment due to "
                    "warehouse or carrier delay, support agents apply automatic compensation:",
                    "Tier A (1 to 3 business days late): $10 store credit issued automatically. "
                    "Tier B (4 or more business days late): full shipping fee refund plus a 10% "
                    "courtesy discount code valid for 60 days.",
                ],
            ),
        ],
        page2=[
            PdfSection(
                heading="3. Lost Parcel Escalation Procedure",
                paragraphs=[
                    "If carrier tracking shows no scan movement for 48 consecutive hours, L1 support "
                    "must initiate a formal carrier trace under SLA-STD-57.",
                    "If the parcel remains unlocated 5 business days after opening the trace, "
                    "the order is declared lost in transit and the customer receives either an "
                    "immediate replacement shipment or a 100% refund without return requirements.",
                ],
            ),
            PdfSection(
                heading="4. Damaged-in-Transit Handling",
                paragraphs=[
                    "Customers reporting crushed outer packaging must submit photographs within 72 "
                    "hours of delivery. Carrier claims over $200 require supervisor verification "
                    "before dispatching a replacement unit.",
                ],
            ),
        ],
    ),
    SamplePdfSpec(
        filename="Warranty_and_Escalation_SOP.pdf",
        title="Hardware Warranty and Support Escalation SOP",
        policy_code="WAR-HW-12",
        page1=[
            PdfSection(
                heading="1. One-Year Hardware Warranty Terms (WAR-HW-12)",
                paragraphs=[
                    "Policy Code: WAR-HW-12. All Electronics hardware products sold directly carry "
                    "a 1-year limited manufacturer hardware warranty starting from the delivered_date.",
                    "Covered Defects: The warranty covers internal component failure, battery defects "
                    "below 70% capacity within 12 months, dead pixels exceeding 3 per display, and "
                    "factory firmware lockups.",
                    "Warranty Exclusions: Liquid spills, cracked screens from accidental drops, power "
                    "surge damage without surge protection, and unauthorized third-party repairs void "
                    "coverage under WAR-HW-12.",
                ],
            ),
            PdfSection(
                heading="2. Support Escalation Matrix (L1 / L2 / L3)",
                paragraphs=[
                    "L1 (Frontline Support): First response within 4 hours. Handles tracking lookups, "
                    "standard return labels, and SLA credits.",
                    "L2 (Technical & QA Specialists): Response within 12 hours. Validates hardware "
                    "defect evidence, approves warranty replacements, and flags policy exceptions.",
                    "L3 (Operations & Vendor Engineering): Response within 24 hours. Resolves "
                    "systemic batch defects, carrier disputes, and executive escalations.",
                ],
            ),
        ],
        page2=[
            PdfSection(
                heading="3. Vendor Escalation and RMA Workflow",
                paragraphs=[
                    "When L2 confirms a recurring hardware failure across 3 or more units of the "
                    "same SKU within 30 days, L3 opens a Vendor RMA batch ticket under WAR-HW-12.",
                    "Vendor Escalation Steps: (1) Collect serial numbers and QA diagnostic logs; "
                    "(2) quarantine remaining warehouse stock for that lot; (3) transmit RMA claim "
                    "to the manufacturer within 48 hours; (4) reconcile supplier credit notes within "
                    "10 business days.",
                ],
            ),
            PdfSection(
                heading="4. Audit Trail Requirements",
                paragraphs=[
                    "Every L2/L3 escalation must reference the original order_id and support_ticket "
                    "ID so Operations Finance can track warranty recovery rates accurately.",
                ],
            ),
        ],
    ),
]


def build_sample_pdf(spec: SamplePdfSpec, out_path: Path) -> Path:
    """Render a 2-page sample PDF to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    heading_style = styles["Heading2"]
    body_style = ParagraphStyle(
        "BodyReadable",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    )

    story = [
        Paragraph(f"{spec.title} ({spec.policy_code})", title_style),
        Spacer(1, 0.15 * inch),
    ]

    for section in spec.page1:
        story.append(Paragraph(section.heading, heading_style))
        for para in section.paragraphs:
            story.append(Paragraph(para, body_style))
        story.append(Spacer(1, 0.1 * inch))

    # Explicit page break ensures every PDF has at least 2 distinct pages for citation tests
    story.append(PageBreak())

    for section in spec.page2:
        story.append(Paragraph(section.heading, heading_style))
        for para in section.paragraphs:
            story.append(Paragraph(para, body_style))
        story.append(Spacer(1, 0.1 * inch))

    doc = SimpleDocTemplate(str(out_path), pagesize=LETTER, title=spec.title)
    doc.build(story)
    return out_path


def generate_all_sample_pdfs(output_dir: Path | str = Path("docs/sample_pdfs")) -> list[Path]:
    """Generate all three policy PDFs in `output_dir` and return their paths."""
    target_dir = Path(output_dir)
    return [build_sample_pdf(spec, target_dir / spec.filename) for spec in SAMPLE_PDFS]


def main() -> None:
    """CLI entrypoint to regenerate the sample PDFs under `docs/sample_pdfs/`."""
    parser = argparse.ArgumentParser(description="Generate sample E-Commerce Operations PDFs.")
    parser.add_argument(
        "--out-dir",
        default="docs/sample_pdfs",
        help="Target directory for generated PDFs (default: docs/sample_pdfs).",
    )
    args = parser.parse_args()
    paths = generate_all_sample_pdfs(args.out_dir)
    for path in paths:
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
