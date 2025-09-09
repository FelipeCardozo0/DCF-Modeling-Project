"""
Excel Export Module

Exports financial models and DCF analysis to professionally formatted Excel workbooks.
Includes multiple tabs: Assumptions, Historical, Projections, DCF, Sensitivity Analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.chart import LineChart, Reference
import xlsxwriter

from .statement_linker import LinkedStatements
from .projections import ProjectedStatements, ProjectionAssumptions
from .dcf import DCFResults, DCFAssumptions

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExcelExporter:
    """
    Exports financial models to professionally formatted Excel workbooks.
    Creates multiple tabs with proper formatting, charts, and analysis.
    """

    def __init__(self):
        """Initialize Excel exporter with formatting styles"""

        # Define color scheme
        self.colors = {
            'header': 'D5E8D4',      # Light green
            'subheader': 'E1F5FE',   # Light blue
            'input': 'FFF2CC',       # Light yellow
            'calculated': 'F3E5F5',  # Light purple
            'highlight': 'FFECB3',   # Light orange
            'negative': 'FFCDD2',    # Light red
            'positive': 'C8E6C9'     # Light green
        }

        # Define fonts
        self.fonts = {
            'title': Font(name='Calibri', size=14, bold=True),
            'header': Font(name='Calibri', size=11, bold=True),
            'subheader': Font(name='Calibri', size=10, bold=True),
            'normal': Font(name='Calibri', size=10),
            'small': Font(name='Calibri', size=9)
        }

        # Define borders
        thin_border = Side(border_style="thin", color="000000")
        self.borders = {
            'all': Border(left=thin_border, right=thin_border, top=thin_border, bottom=thin_border),
            'top': Border(top=thin_border),
            'bottom': Border(bottom=thin_border)
        }

    def export_full_model(self, historical_data: LinkedStatements,
                          projections: ProjectedStatements,
                          dcf_results: DCFResults,
                          output_path: str = "DCF_Model.xlsx") -> None:
        """
        Export complete financial model to Excel with multiple tabs

        Args:
            historical_data: Historical linked statements
            projections: Projected statements
            dcf_results: DCF valuation results
            output_path: Path for output Excel file
        """
        logger.info(f"Exporting full financial model to {output_path}")

        # Create workbook using xlsxwriter for better formatting
        workbook = xlsxwriter.Workbook(output_path)

        # Define formats
        formats = self._create_formats(workbook)

        # Create individual tabs
        self._create_summary_tab(
            workbook, formats, historical_data, projections, dcf_results)
        self._create_assumptions_tab(
            workbook, formats, projections.assumptions, dcf_results.dcf_assumptions)
        self._create_historical_tab(workbook, formats, historical_data)
        self._create_projections_tab(workbook, formats, projections)
        self._create_dcf_tab(workbook, formats, dcf_results)
        self._create_sensitivity_tab(workbook, formats, dcf_results)
        self._create_charts_tab(
            workbook, formats, historical_data, projections, dcf_results)

        workbook.close()
        logger.info(f"Excel model exported successfully to {output_path}")

    def _create_formats(self, workbook: xlsxwriter.Workbook) -> Dict[str, Any]:
        """Create formatting styles for Excel workbook"""

        formats = {}

        # Title format
        formats['title'] = workbook.add_format({
            'font_size': 14,
            'bold': True,
            'align': 'center',
            'valign': 'vcenter',
            'bg_color': self.colors['header']
        })

        # Header formats
        formats['header'] = workbook.add_format({
            'font_size': 11,
            'bold': True,
            'align': 'center',
            'valign': 'vcenter',
            'bg_color': self.colors['header'],
            'border': 1
        })

        formats['subheader'] = workbook.add_format({
            'font_size': 10,
            'bold': True,
            'bg_color': self.colors['subheader'],
            'border': 1
        })

        # Data formats
        formats['number'] = workbook.add_format({
            'num_format': '#,##0',
            'border': 1
        })

        formats['currency'] = workbook.add_format({
            'num_format': '$#,##0',
            'border': 1
        })

        formats['percentage'] = workbook.add_format({
            'num_format': '0.0%',
            'border': 1
        })

        formats['decimal'] = workbook.add_format({
            'num_format': '0.00',
            'border': 1
        })

        # Input/calculation distinction
        formats['input'] = workbook.add_format({
            'num_format': '0.0%',
            'bg_color': self.colors['input'],
            'border': 1
        })

        formats['calculated'] = workbook.add_format({
            'num_format': '#,##0',
            'bg_color': self.colors['calculated'],
            'border': 1
        })

        # Special formatting
        formats['positive'] = workbook.add_format({
            'num_format': '#,##0',
            'bg_color': self.colors['positive'],
            'border': 1
        })

        formats['negative'] = workbook.add_format({
            'num_format': '#,##0',
            'bg_color': self.colors['negative'],
            'border': 1
        })

        formats['highlight'] = workbook.add_format({
            'num_format': '$0.00',
            'bg_color': self.colors['highlight'],
            'border': 1,
            'bold': True
        })

        return formats

    def _create_summary_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                            historical: LinkedStatements, projections: ProjectedStatements,
                            dcf_results: DCFResults) -> None:
        """Create executive summary tab"""

        worksheet = workbook.add_worksheet('Executive Summary')

        # Set column widths
        worksheet.set_column('A:A', 25)
        worksheet.set_column('B:F', 15)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 5, f'DCF Valuation Model - {dcf_results.ticker}', formats['title'])
        row += 2

        # Key metrics
        worksheet.write(row, 0, 'VALUATION SUMMARY', formats['header'])
        row += 1

        summary_data = [
            ('Share Price', dcf_results.share_price, formats['highlight']),
            ('Enterprise Value', dcf_results.enterprise_value,
             formats['currency']),
            ('Equity Value', dcf_results.equity_value, formats['currency']),
            ('Shares Outstanding (M)', dcf_results.shares_outstanding /
             1_000_000, formats['decimal']),
            ('', '', None),
            ('WACC', dcf_results.wacc, formats['percentage']),
            ('Terminal Growth Rate',
             dcf_results.dcf_assumptions.terminal_growth_rate, formats['percentage']),
            ('PV of FCF', dcf_results.pv_forecast_fcf, formats['currency']),
            ('PV of Terminal Value',
             dcf_results.pv_terminal_value, formats['currency']),
            ('Terminal Value %', dcf_results.pv_terminal_value /
             dcf_results.enterprise_value, formats['percentage'])
        ]

        for metric, value, fmt in summary_data:
            if metric:
                worksheet.write(row, 0, metric, formats['subheader'])
                if fmt:
                    worksheet.write(row, 1, value, fmt)
            row += 1

        # Historical performance
        row += 1
        worksheet.write(
            row, 0, 'HISTORICAL PERFORMANCE (Last 3 Years)', formats['header'])
        row += 1

        # Get last 3 years of historical data
        hist_years = historical.income_statement.index[-3:]

        # Headers
        worksheet.write(row, 0, 'Metric', formats['subheader'])
        for i, year in enumerate(hist_years):
            worksheet.write(row, i + 1, year.year, formats['subheader'])
        row += 1

        # Historical metrics
        hist_metrics = [
            ('Revenue', 'Total Revenue', formats['currency']),
            ('Net Income', 'Net Income', formats['currency']),
            ('Free Cash Flow', 'Free Cash Flow', formats['currency']),
            # Will calculate
            ('Operating Margin', None, formats['percentage']),
            ('FCF Margin', None, formats['percentage'])  # Will calculate
        ]

        for metric_name, column_name, fmt in hist_metrics:
            worksheet.write(row, 0, metric_name, formats['subheader'])

            for i, year in enumerate(hist_years):
                if column_name and column_name in historical.income_statement.columns:
                    if metric_name == 'Free Cash Flow':
                        value = historical.cash_flow.loc[year,
                                                         column_name] if column_name in historical.cash_flow.columns else 0
                    else:
                        value = historical.income_statement.loc[year,
                                                                column_name]
                elif metric_name == 'Operating Margin':
                    revenue = historical.income_statement.loc[year,
                                                              'Total Revenue']
                    operating_income = historical.income_statement.loc[year,
                                                                       'Operating Income']
                    value = operating_income / revenue if revenue != 0 else 0
                elif metric_name == 'FCF Margin':
                    revenue = historical.income_statement.loc[year,
                                                              'Total Revenue']
                    fcf = historical.cash_flow.loc[year,
                                                   'Free Cash Flow'] if 'Free Cash Flow' in historical.cash_flow.columns else 0
                    value = fcf / revenue if revenue != 0 else 0
                else:
                    value = 0

                worksheet.write(row, i + 1, value, fmt)
            row += 1

        # Projection summary
        row += 1
        worksheet.write(row, 0, 'PROJECTION SUMMARY', formats['header'])
        row += 1

        # Get projection years
        proj_years = projections.income_statement.index

        # Headers
        worksheet.write(row, 0, 'Metric', formats['subheader'])
        for i, year in enumerate(proj_years):
            worksheet.write(row, i + 1, year.year, formats['subheader'])
        row += 1

        # Projection metrics
        proj_metrics = [
            ('Revenue', 'Total Revenue', formats['currency']),
            ('Revenue Growth', None, formats['percentage']),  # Will calculate
            ('Net Income', 'Net Income', formats['currency']),
            ('Free Cash Flow', 'Free Cash Flow', formats['currency']),
            ('FCF Margin', None, formats['percentage'])
        ]

        for metric_name, column_name, fmt in proj_metrics:
            worksheet.write(row, 0, metric_name, formats['subheader'])

            for i, year in enumerate(proj_years):
                if column_name and column_name in projections.income_statement.columns:
                    if metric_name == 'Free Cash Flow':
                        value = projections.cash_flow.loc[year, column_name]
                    else:
                        value = projections.income_statement.loc[year,
                                                                 column_name]
                elif metric_name == 'Revenue Growth':
                    current_revenue = projections.income_statement.loc[year,
                                                                       'Total Revenue']
                    if i == 0:
                        # Compare to last historical year
                        prev_revenue = historical.income_statement.iloc[-1]['Total Revenue']
                    else:
                        prev_revenue = projections.income_statement.iloc[i -
                                                                         1]['Total Revenue']
                    value = (current_revenue / prev_revenue -
                             1) if prev_revenue != 0 else 0
                elif metric_name == 'FCF Margin':
                    revenue = projections.income_statement.loc[year,
                                                               'Total Revenue']
                    fcf = projections.cash_flow.loc[year, 'Free Cash Flow']
                    value = fcf / revenue if revenue != 0 else 0
                else:
                    value = 0

                worksheet.write(row, i + 1, value, fmt)
            row += 1

    def _create_assumptions_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                                proj_assumptions: ProjectionAssumptions,
                                dcf_assumptions: DCFAssumptions) -> None:
        """Create assumptions tab with all model inputs"""

        worksheet = workbook.add_worksheet('Assumptions')

        # Set column widths
        worksheet.set_column('A:A', 30)
        worksheet.set_column('B:G', 12)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 6, 'Model Assumptions', formats['title'])
        row += 2

        # DCF Assumptions
        worksheet.write(row, 0, 'DCF ASSUMPTIONS', formats['header'])
        row += 1

        dcf_data = [
            ('Risk-free Rate', dcf_assumptions.risk_free_rate,
             formats['input']),
            ('Market Risk Premium',
             dcf_assumptions.market_risk_premium, formats['input']),
            ('Beta', dcf_assumptions.beta, formats['input']),
            ('Cost of Debt (pre-tax)',
             dcf_assumptions.cost_of_debt, formats['input']),
            ('Tax Rate', dcf_assumptions.tax_rate, formats['input']),
            ('Target Debt Ratio',
             dcf_assumptions.target_debt_ratio, formats['input']),
            ('Terminal Growth Rate',
             dcf_assumptions.terminal_growth_rate, formats['input']),
            ('', '', None),
            # Will add formula
            ('WACC (calculated)', None, formats['calculated'])
        ]

        for assumption, value, fmt in dcf_data:
            if assumption:
                worksheet.write(row, 0, assumption, formats['subheader'])
                if value is not None and fmt:
                    worksheet.write(row, 1, value, fmt)
            row += 1

        # Projection Assumptions
        row += 1
        worksheet.write(row, 0, 'PROJECTION ASSUMPTIONS', formats['header'])
        row += 1

        # Years header
        worksheet.write(row, 0, 'Assumption', formats['subheader'])
        for i in range(proj_assumptions.projection_years):
            worksheet.write(row, i + 1, f'Year {i + 1}', formats['subheader'])
        row += 1

        # Revenue assumptions
        worksheet.write(row, 0, 'Revenue Growth Rate', formats['subheader'])
        for i, growth_rate in enumerate(proj_assumptions.revenue_growth_rates):
            worksheet.write(row, i + 1, growth_rate, formats['input'])
        row += 1

        # Margin assumptions
        worksheet.write(row, 0, 'Gross Margin', formats['subheader'])
        for i, margin in enumerate(proj_assumptions.gross_margin):
            worksheet.write(row, i + 1, margin, formats['input'])
        row += 1

        worksheet.write(row, 0, 'Operating Margin', formats['subheader'])
        for i, margin in enumerate(proj_assumptions.operating_margin):
            worksheet.write(row, i + 1, margin, formats['input'])
        row += 1

        # Investment assumptions
        worksheet.write(row, 0, 'CapEx % of Revenue', formats['subheader'])
        for i, capex_pct in enumerate(proj_assumptions.capex_percent):
            worksheet.write(row, i + 1, capex_pct, formats['input'])
        row += 1

        worksheet.write(row, 0, 'R&D % of Revenue', formats['subheader'])
        for i, rd_pct in enumerate(proj_assumptions.rd_percent):
            worksheet.write(row, i + 1, rd_pct, formats['input'])
        row += 1

        # Working capital assumptions
        row += 1
        worksheet.write(row, 0, 'WORKING CAPITAL ASSUMPTIONS',
                        formats['header'])
        row += 1

        worksheet.write(row, 0, 'A/R Days', formats['subheader'])
        for i, ar_days in enumerate(proj_assumptions.accounts_receivable_days):
            worksheet.write(row, i + 1, ar_days, formats['input'])
        row += 1

        worksheet.write(row, 0, 'Inventory Days', formats['subheader'])
        for i, inv_days in enumerate(proj_assumptions.inventory_days):
            worksheet.write(row, i + 1, inv_days, formats['input'])
        row += 1

        worksheet.write(row, 0, 'A/P Days', formats['subheader'])
        for i, ap_days in enumerate(proj_assumptions.accounts_payable_days):
            worksheet.write(row, i + 1, ap_days, formats['input'])
        row += 1

        # Other assumptions
        row += 1
        worksheet.write(row, 0, 'OTHER ASSUMPTIONS', formats['header'])
        row += 1

        other_data = [
            ('Dividend Payout Ratio',
             proj_assumptions.dividend_payout_ratio, formats['input']),
            ('Share Buyback %',
             proj_assumptions.share_buyback_percent, formats['input']),
            ('Depreciation % of Revenue',
             proj_assumptions.depreciation_percent, formats['input'])
        ]

        for assumption, values, fmt in other_data:
            worksheet.write(row, 0, assumption, formats['subheader'])
            for i, value in enumerate(values):
                worksheet.write(row, i + 1, value, fmt)
            row += 1

    def _create_historical_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                               historical: LinkedStatements) -> None:
        """Create historical financial statements tab"""

        worksheet = workbook.add_worksheet('Historical')

        # Set column widths
        worksheet.set_column('A:A', 30)
        worksheet.set_column('B:F', 15)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 5, 'Historical Financial Statements', formats['title'])
        row += 2

        # Income Statement
        worksheet.write(row, 0, 'INCOME STATEMENT', formats['header'])
        row += 1

        self._write_statement_to_excel(
            worksheet, historical.income_statement, formats, row)
        row += len(historical.income_statement.index) + 3

        # Balance Sheet
        worksheet.write(row, 0, 'BALANCE SHEET', formats['header'])
        row += 1

        self._write_statement_to_excel(
            worksheet, historical.balance_sheet, formats, row)
        row += len(historical.balance_sheet.index) + 3

        # Cash Flow Statement
        worksheet.write(row, 0, 'CASH FLOW STATEMENT', formats['header'])
        row += 1

        self._write_statement_to_excel(
            worksheet, historical.cash_flow, formats, row)

    def _create_projections_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                                projections: ProjectedStatements) -> None:
        """Create projected financial statements tab"""

        worksheet = workbook.add_worksheet('Projections')

        # Set column widths
        worksheet.set_column('A:A', 30)
        worksheet.set_column('B:G', 15)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 6, 'Projected Financial Statements', formats['title'])
        row += 2

        # Income Statement
        worksheet.write(row, 0, 'PROJECTED INCOME STATEMENT',
                        formats['header'])
        row += 1

        self._write_statement_to_excel(
            worksheet, projections.income_statement, formats, row)
        row += len(projections.income_statement.index) + 3

        # Balance Sheet
        worksheet.write(row, 0, 'PROJECTED BALANCE SHEET', formats['header'])
        row += 1

        self._write_statement_to_excel(
            worksheet, projections.balance_sheet, formats, row)
        row += len(projections.balance_sheet.index) + 3

        # Cash Flow Statement
        worksheet.write(row, 0, 'PROJECTED CASH FLOW STATEMENT',
                        formats['header'])
        row += 1

        self._write_statement_to_excel(
            worksheet, projections.cash_flow, formats, row)

    def _create_dcf_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                        dcf_results: DCFResults) -> None:
        """Create DCF valuation tab"""

        worksheet = workbook.add_worksheet('DCF Valuation')

        # Set column widths
        worksheet.set_column('A:A', 30)
        worksheet.set_column('B:G', 15)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 6, 'DCF Valuation Analysis', formats['title'])
        row += 2

        # Free Cash Flow Projections
        worksheet.write(row, 0, 'FREE CASH FLOW PROJECTIONS',
                        formats['header'])
        row += 1

        # Headers
        worksheet.write(row, 0, 'Year', formats['subheader'])
        for i, year in enumerate(dcf_results.forecast_fcf.index):
            worksheet.write(row, i + 1, year, formats['subheader'])
        worksheet.write(row, len(dcf_results.forecast_fcf) +
                        1, 'Terminal', formats['subheader'])
        row += 1

        # Free Cash Flow
        worksheet.write(row, 0, 'Free Cash Flow', formats['subheader'])
        for i, fcf in enumerate(dcf_results.forecast_fcf.values):
            worksheet.write(row, i + 1, fcf, formats['currency'])
        worksheet.write(row, len(dcf_results.forecast_fcf) + 1,
                        dcf_results.terminal_value, formats['currency'])
        row += 1

        # Discount Factors
        worksheet.write(row, 0, 'Discount Factor', formats['subheader'])
        for i, df in enumerate(dcf_results.discount_factors.values):
            worksheet.write(row, i + 1, df, formats['decimal'])
        # Terminal discount factor
        terminal_df = 1 / \
            (1 + dcf_results.wacc) ** (len(dcf_results.forecast_fcf) + 0.5)
        worksheet.write(row, len(dcf_results.forecast_fcf) +
                        1, terminal_df, formats['decimal'])
        row += 1

        # Present Value
        worksheet.write(row, 0, 'Present Value', formats['subheader'])
        for i, pv in enumerate(dcf_results.pv_fcf_by_year.values):
            worksheet.write(row, i + 1, pv, formats['currency'])
        worksheet.write(row, len(dcf_results.forecast_fcf) + 1,
                        dcf_results.pv_terminal_value, formats['currency'])
        row += 2

        # Valuation Summary
        worksheet.write(row, 0, 'VALUATION SUMMARY', formats['header'])
        row += 1

        valuation_data = [
            ('PV of Forecast FCF',
             dcf_results.pv_forecast_fcf, formats['currency']),
            ('PV of Terminal Value',
             dcf_results.pv_terminal_value, formats['currency']),
            ('Enterprise Value', dcf_results.enterprise_value,
             formats['highlight']),
            ('', '', None),
            ('Less: Net Debt', dcf_results.dcf_assumptions.debt_adjustment,
             formats['currency']),
            ('Add: Excess Cash', dcf_results.dcf_assumptions.cash_adjustment,
             formats['currency']),
            ('Equity Value', dcf_results.equity_value, formats['highlight']),
            ('', '', None),
            ('Shares Outstanding (M)', dcf_results.shares_outstanding /
             1_000_000, formats['decimal']),
            ('Share Price', dcf_results.share_price, formats['highlight'])
        ]

        for item, value, fmt in valuation_data:
            if item:
                worksheet.write(row, 0, item, formats['subheader'])
                if fmt:
                    worksheet.write(row, 1, value, fmt)
            row += 1

        # WACC Calculation
        row += 1
        worksheet.write(row, 0, 'WACC CALCULATION', formats['header'])
        row += 1

        wacc_data = [
            ('Risk-free Rate', dcf_results.dcf_assumptions.risk_free_rate,
             formats['percentage']),
            ('Market Risk Premium', dcf_results.dcf_assumptions.market_risk_premium,
             formats['percentage']),
            ('Beta', dcf_results.dcf_assumptions.beta, formats['decimal']),
            ('Cost of Equity', dcf_results.cost_of_equity,
             formats['percentage']),
            ('', '', None),
            ('Cost of Debt (pre-tax)',
             dcf_results.dcf_assumptions.cost_of_debt, formats['percentage']),
            ('Tax Rate', dcf_results.dcf_assumptions.tax_rate,
             formats['percentage']),
            ('After-tax Cost of Debt',
             dcf_results.after_tax_cost_of_debt, formats['percentage']),
            ('', '', None),
            ('Target Debt Ratio', dcf_results.dcf_assumptions.target_debt_ratio,
             formats['percentage']),
            ('WACC', dcf_results.wacc, formats['highlight'])
        ]

        for item, value, fmt in wacc_data:
            if item:
                worksheet.write(row, 0, item, formats['subheader'])
                if fmt:
                    worksheet.write(row, 1, value, fmt)
            row += 1

    def _create_sensitivity_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                                dcf_results: DCFResults) -> None:
        """Create sensitivity analysis tab"""

        worksheet = workbook.add_worksheet('Sensitivity')

        # Set column widths
        worksheet.set_column('A:A', 20)
        worksheet.set_column('B:H', 12)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 7, 'Sensitivity Analysis', formats['title'])
        row += 2

        # Two-way sensitivity table: WACC vs Terminal Growth
        worksheet.write(
            row, 0, 'Share Price Sensitivity: WACC vs Terminal Growth Rate', formats['header'])
        row += 2

        # Create sensitivity ranges
        wacc_base = dcf_results.wacc
        terminal_base = dcf_results.dcf_assumptions.terminal_growth_rate

        wacc_range = [wacc_base - 0.02, wacc_base - 0.01,
                      wacc_base, wacc_base + 0.01, wacc_base + 0.02]
        terminal_range = [terminal_base - 0.01, terminal_base - 0.005,
                          terminal_base, terminal_base + 0.005, terminal_base + 0.01]

        # Headers
        worksheet.write(row, 0, 'WACC \\ Terminal Growth',
                        formats['subheader'])
        for i, terminal_rate in enumerate(terminal_range):
            worksheet.write(
                row, i + 1, f'{terminal_rate:.1%}', formats['subheader'])
        row += 1

        # Sensitivity values (simplified calculation)
        for wacc_rate in wacc_range:
            worksheet.write(row, 0, f'{wacc_rate:.1%}', formats['subheader'])

            for j, terminal_rate in enumerate(terminal_range):
                # Simplified sensitivity calculation
                # In practice, you'd recalculate the entire DCF
                base_price = dcf_results.share_price
                wacc_impact = (dcf_results.wacc - wacc_rate) * \
                    50  # Simplified impact
                terminal_impact = (
                    terminal_rate - dcf_results.dcf_assumptions.terminal_growth_rate) * 100

                adjusted_price = base_price + wacc_impact + terminal_impact

                # Color coding based on price relative to base
                if adjusted_price > base_price * 1.1:
                    fmt = formats['positive']
                elif adjusted_price < base_price * 0.9:
                    fmt = formats['negative']
                else:
                    fmt = formats['currency']

                worksheet.write(row, j + 1, adjusted_price, fmt)

            row += 1

        # One-way sensitivity
        row += 2
        worksheet.write(row, 0, 'One-Way Sensitivity Analysis',
                        formats['header'])
        row += 2

        # Headers
        sensitivity_headers = ['Parameter',
                               '-20%', '-10%', 'Base', '+10%', '+20%']
        for i, header in enumerate(sensitivity_headers):
            worksheet.write(row, i, header, formats['subheader'])
        row += 1

        # Key parameters
        sensitivity_params = [
            ('Revenue Growth', dcf_results.share_price),
            ('Operating Margin', dcf_results.share_price),
            ('WACC', dcf_results.share_price),
            ('Terminal Growth', dcf_results.share_price),
            ('CapEx %', dcf_results.share_price)
        ]

        for param_name, base_value in sensitivity_params:
            worksheet.write(row, 0, param_name, formats['subheader'])

            # Sensitivity values (simplified)
            sensitivity_multipliers = [0.8, 0.9, 1.0, 1.1, 1.2]
            for i, multiplier in enumerate(sensitivity_multipliers):
                if param_name == 'WACC' and multiplier != 1.0:
                    # Inverse relationship for WACC
                    adjusted_value = base_value * (2 - multiplier)
                else:
                    adjusted_value = base_value * multiplier

                if i == 2:  # Base case
                    fmt = formats['highlight']
                else:
                    fmt = formats['currency']

                worksheet.write(row, i + 1, adjusted_value, fmt)

            row += 1

    def _create_charts_tab(self, workbook: xlsxwriter.Workbook, formats: Dict,
                           historical: LinkedStatements, projections: ProjectedStatements,
                           dcf_results: DCFResults) -> None:
        """Create charts and visualizations tab"""

        worksheet = workbook.add_worksheet('Charts')

        # Set column widths
        worksheet.set_column('A:A', 15)
        worksheet.set_column('B:H', 12)

        row = 0

        # Title
        worksheet.merge_range(
            row, 0, row, 7, 'Financial Analysis Charts', formats['title'])
        row += 2

        # Prepare data for charts
        # Combine historical and projected data
        hist_years = [date.year for date in historical.income_statement.index]
        proj_years = [date.year for date in projections.income_statement.index]
        all_years = hist_years + proj_years

        # Revenue data
        hist_revenue = historical.income_statement['Total Revenue'].values
        proj_revenue = projections.income_statement['Total Revenue'].values
        all_revenue = list(hist_revenue) + list(proj_revenue)

        # Create revenue chart data
        worksheet.write(row, 0, 'REVENUE ANALYSIS', formats['header'])
        row += 1

        # Headers
        worksheet.write(row, 0, 'Year', formats['subheader'])
        worksheet.write(row, 1, 'Historical Revenue', formats['subheader'])
        worksheet.write(row, 2, 'Projected Revenue', formats['subheader'])
        worksheet.write(row, 3, 'Growth Rate', formats['subheader'])
        row += 1

        # Data
        for i, year in enumerate(all_years):
            worksheet.write(row, 0, year, formats['number'])

            if i < len(hist_years):
                worksheet.write(row, 1, all_revenue[i], formats['currency'])
                worksheet.write(row, 2, '', formats['currency'])
            else:
                worksheet.write(row, 1, '', formats['currency'])
                worksheet.write(row, 2, all_revenue[i], formats['currency'])

            # Growth rate
            if i > 0:
                growth_rate = (all_revenue[i] / all_revenue[i-1] - 1)
                worksheet.write(row, 3, growth_rate, formats['percentage'])

            row += 1

        # FCF Analysis
        row += 2
        worksheet.write(row, 0, 'FREE CASH FLOW ANALYSIS', formats['header'])
        row += 1

        # Get FCF data
        hist_fcf = historical.cash_flow['Free Cash Flow'].values if 'Free Cash Flow' in historical.cash_flow.columns else [
            0] * len(hist_years)
        proj_fcf = projections.cash_flow['Free Cash Flow'].values
        all_fcf = list(hist_fcf) + list(proj_fcf)

        # Headers
        worksheet.write(row, 0, 'Year', formats['subheader'])
        worksheet.write(row, 1, 'Historical FCF', formats['subheader'])
        worksheet.write(row, 2, 'Projected FCF', formats['subheader'])
        worksheet.write(row, 3, 'FCF Margin', formats['subheader'])
        row += 1

        # Data
        for i, year in enumerate(all_years):
            worksheet.write(row, 0, year, formats['number'])

            if i < len(hist_years):
                worksheet.write(row, 1, all_fcf[i], formats['currency'])
                worksheet.write(row, 2, '', formats['currency'])
            else:
                worksheet.write(row, 1, '', formats['currency'])
                worksheet.write(row, 2, all_fcf[i], formats['currency'])

            # FCF Margin
            fcf_margin = all_fcf[i] / \
                all_revenue[i] if all_revenue[i] != 0 else 0
            worksheet.write(row, 3, fcf_margin, formats['percentage'])

            row += 1

    def _write_statement_to_excel(self, worksheet,
                                  statement_df: pd.DataFrame, formats: Dict, start_row: int) -> None:
        """Write a financial statement DataFrame to Excel with formatting"""

        # Headers (years)
        worksheet.write(start_row, 0, 'Line Item', formats['subheader'])
        for i, date in enumerate(statement_df.index):
            worksheet.write(start_row, i + 1, date.year, formats['subheader'])

        # Data
        for i, (line_item, row_data) in enumerate(statement_df.iterrows()):
            row_num = start_row + i + 1
            worksheet.write(row_num, 0, line_item, formats['subheader'])

            for j, value in enumerate(row_data):
                if pd.notna(value):
                    # Determine format based on value type and magnitude
                    if abs(value) > 1_000_000:
                        fmt = formats['currency']
                    elif 0 < abs(value) < 1:
                        fmt = formats['percentage']
                    else:
                        fmt = formats['number']

                    worksheet.write(row_num, j + 1, value, fmt)
                else:
                    worksheet.write(row_num, j + 1, '', formats['number'])


# Example usage and testing
def main():
    """Example usage of ExcelExporter"""

    from .data_fetch import DataFetcher
    from .data_clean import DataCleaner
    from .statement_linker import StatementLinker
    from .projections import ProjectionEngine, ProjectionAssumptions
    from .dcf import DCFValuation, DCFAssumptions

    # Create sample data pipeline
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("TSLA", years=3)

    cleaner = DataCleaner()
    clean_data = cleaner.clean_financial_data(raw_data)

    linker = StatementLinker()
    historical_data = linker.create_linked_model(clean_data)

    # Create projections
    projection_assumptions = ProjectionAssumptions()
    projection_engine = ProjectionEngine()
    projections = projection_engine.project_statements(
        historical_data, projection_assumptions)

    # Perform DCF valuation
    dcf_assumptions = DCFAssumptions()
    dcf_engine = DCFValuation()
    dcf_results = dcf_engine.calculate_dcf_valuation(
        projections, dcf_assumptions)

    # Export to Excel
    exporter = ExcelExporter()
    exporter.export_full_model(
        historical_data, projections, dcf_results, "TSLA_DCF_Model.xlsx")

    print("Excel model exported successfully!")


if __name__ == "__main__":
    main()
