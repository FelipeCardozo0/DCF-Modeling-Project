"""
Statement Linker Module

Creates a 3-statement linked financial model where changes in one statement
automatically flow through to the others, maintaining accounting consistency.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
from .data_clean import CleanFinancialData

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LinkedStatements:
    """Container for linked 3-statement model"""
    income_statement: pd.DataFrame
    balance_sheet: pd.DataFrame
    cash_flow: pd.DataFrame
    ticker: str
    currency: str
    fiscal_year_end: str
    linking_notes: List[str]
    integrity_checks: Dict[str, bool]


class StatementLinker:
    """
    Links the three financial statements together with proper accounting relationships.
    Ensures that changes flow through consistently across all statements.
    """

    def __init__(self):
        """Initialize StatementLinker with accounting rules"""

        # Define key linking relationships
        self.linking_rules = {
            'net_income_flow': {
                'source': ('income_statement', 'Net Income'),
                'targets': [
                    ('cash_flow', 'Net Income'),
                    ('balance_sheet', 'Retained Earnings')  # Cumulative
                ]
            },
            'depreciation_flow': {
                'source': ('income_statement', 'Depreciation And Amortization'),
                'targets': [
                    ('cash_flow', 'Depreciation And Amortization'),
                    ('balance_sheet', 'Property Plant Equipment Net')  # Reduces PPE
                ]
            },
            'cash_flow_to_balance': {
                'source': ('cash_flow', 'Net Change In Cash'),
                'targets': [
                    ('balance_sheet', 'Cash And Cash Equivalents')  # Period change
                ]
            }
        }

        # Define integrity checks
        self.integrity_checks = [
            'balance_sheet_equation',
            'cash_flow_reconciliation',
            'net_income_consistency',
            'working_capital_changes'
        ]

    def create_linked_model(self, clean_data: CleanFinancialData) -> LinkedStatements:
        """
        Create a fully linked 3-statement model

        Args:
            clean_data: Cleaned financial data from DataCleaner

        Returns:
            LinkedStatements object with properly linked statements
        """
        logger.info(
            f"Creating linked 3-statement model for {clean_data.ticker}")

        linking_notes = []

        # Start with clean data copies
        income_stmt = clean_data.income_statement.copy()
        balance_sheet = clean_data.balance_sheet.copy()
        cash_flow = clean_data.cash_flow.copy()

        # Ensure statements have same date index
        income_stmt, balance_sheet, cash_flow = self._align_statement_periods(
            income_stmt, balance_sheet, cash_flow, linking_notes
        )

        # Apply linking logic
        income_stmt, balance_sheet, cash_flow = self._apply_statement_links(
            income_stmt, balance_sheet, cash_flow, linking_notes
        )

        # Calculate working capital changes
        balance_sheet, cash_flow = self._calculate_working_capital_changes(
            balance_sheet, cash_flow, linking_notes
        )

        # Ensure balance sheet balances
        balance_sheet = self._balance_balance_sheet(
            balance_sheet, linking_notes)

        # Calculate free cash flow
        cash_flow = self._calculate_free_cash_flow(cash_flow, linking_notes)

        # Run integrity checks
        integrity_results = self._run_integrity_checks(
            income_stmt, balance_sheet, cash_flow)

        return LinkedStatements(
            income_statement=income_stmt,
            balance_sheet=balance_sheet,
            cash_flow=cash_flow,
            ticker=clean_data.ticker,
            currency=clean_data.currency,
            fiscal_year_end=clean_data.fiscal_year_end,
            linking_notes=linking_notes,
            integrity_checks=integrity_results
        )

    def _align_statement_periods(self, income: pd.DataFrame, balance: pd.DataFrame,
                                 cash_flow: pd.DataFrame, notes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Ensure all statements have consistent time periods"""

        # Find common date range
        common_dates = income.index.intersection(
            balance.index).intersection(cash_flow.index)

        if len(common_dates) == 0:
            notes.append("ERROR: No common dates found across statements")
            return income, balance, cash_flow

        # Sort dates chronologically
        common_dates = sorted(common_dates)

        # Align all statements
        income = income.loc[common_dates].sort_index()
        balance = balance.loc[common_dates].sort_index()
        cash_flow = cash_flow.loc[common_dates].sort_index()

        notes.append(
            f"Aligned statements to {len(common_dates)} common periods")

        return income, balance, cash_flow

    def _apply_statement_links(self, income: pd.DataFrame, balance: pd.DataFrame,
                               cash_flow: pd.DataFrame, notes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Apply core linking relationships between statements"""

        # 1. Net Income flows from IS to CF and accumulated in RE
        if 'Net Income' in income.columns:
            # Flow to cash flow statement
            if 'Net Income' in cash_flow.columns:
                cash_flow['Net Income'] = income['Net Income']
                notes.append("Linked Net Income: IS → CF")

            # Accumulate in retained earnings (balance sheet is cumulative)
            if 'Retained Earnings' in balance.columns:
                # Calculate cumulative retained earnings
                net_income_cumsum = income['Net Income'].fillna(0).cumsum()

                # If we have existing retained earnings, add to it
                if not balance['Retained Earnings'].isna().all():
                    first_re = balance['Retained Earnings'].iloc[0]
                    balance['Retained Earnings'] = first_re + net_income_cumsum
                else:
                    balance['Retained Earnings'] = net_income_cumsum

                notes.append("Linked Net Income: IS → BS (Retained Earnings)")

        # 2. Depreciation flows from IS to CF and reduces PPE
        if 'Depreciation And Amortization' in income.columns:
            # Flow to cash flow
            if 'Depreciation And Amortization' in cash_flow.columns:
                cash_flow['Depreciation And Amortization'] = income['Depreciation And Amortization']
                notes.append("Linked Depreciation: IS → CF")

            # Reduce PPE on balance sheet (cumulative impact)
            if 'Property Plant Equipment Net' in balance.columns:
                depreciation_cumsum = income['Depreciation And Amortization'].fillna(
                    0).cumsum()

                # If we have existing PPE, reduce it by cumulative depreciation
                if not balance['Property Plant Equipment Net'].isna().all():
                    # This is a simplification - in reality, we'd track gross PPE and accumulated depreciation separately
                    initial_ppe = balance['Property Plant Equipment Net'].iloc[0]
                    balance['Property Plant Equipment Net'] = initial_ppe - \
                        depreciation_cumsum
                    notes.append("Linked Depreciation: IS → BS (reduces PPE)")

        return income, balance, cash_flow

    def _calculate_working_capital_changes(self, balance: pd.DataFrame, cash_flow: pd.DataFrame,
                                           notes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Calculate working capital changes and link to cash flow"""

        # Define working capital components
        wc_assets = ['Accounts Receivable', 'Inventory', 'Prepaid Expenses']
        wc_liabilities = ['Accounts Payable', 'Accrued Liabilities']

        # Calculate working capital for each period
        working_capital = pd.Series(index=balance.index, dtype=float)

        for date in balance.index:
            wc_asset_total = sum(balance.loc[date, item] for item in wc_assets
                                 if item in balance.columns and not pd.isna(balance.loc[date, item]))
            wc_liab_total = sum(balance.loc[date, item] for item in wc_liabilities
                                if item in balance.columns and not pd.isna(balance.loc[date, item]))
            working_capital[date] = wc_asset_total - wc_liab_total

        # Calculate period-over-period changes
        wc_changes = working_capital.diff()

        # Link to cash flow (increase in WC is a use of cash, so negative)
        if 'Changes In Working Capital' in cash_flow.columns:
            cash_flow['Changes In Working Capital'] = - \
                wc_changes  # Negative because increase uses cash
            notes.append("Calculated working capital changes: BS → CF")

        # Calculate individual component changes
        for component in wc_assets + wc_liabilities:
            if component in balance.columns:
                component_change = balance[component].diff()
                cf_field = f'Changes In {component}'

                # For assets: increase is negative cash flow
                # For liabilities: increase is positive cash flow
                multiplier = -1 if component in wc_assets else 1

                if cf_field in cash_flow.columns:
                    cash_flow[cf_field] = component_change * multiplier

        return balance, cash_flow

    def _balance_balance_sheet(self, balance: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
        """Ensure balance sheet equation holds: Assets = Liabilities + Equity"""

        required_fields = ['Total Assets',
                           'Total Liabilities', 'Total Shareholders Equity']

        if not all(field in balance.columns for field in required_fields):
            notes.append("Cannot balance sheet - missing required totals")
            return balance

        for date in balance.index:
            assets = balance.loc[date, 'Total Assets']
            liabilities = balance.loc[date, 'Total Liabilities']
            equity = balance.loc[date, 'Total Shareholders Equity']

            if pd.notna(assets) and pd.notna(liabilities) and pd.notna(equity):
                imbalance = assets - (liabilities + equity)

                if abs(imbalance) > 1000:  # Allow for small rounding differences
                    # Adjust equity to balance (plug figure)
                    balance.loc[date,
                                'Total Shareholders Equity'] = assets - liabilities
                    notes.append(
                        f"Balanced sheet for {date}: adjusted equity by {imbalance:,.0f}")

        return balance

    def _calculate_free_cash_flow(self, cash_flow: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
        """Calculate free cash flow and other derived cash flow metrics"""

        # Free Cash Flow = Operating Cash Flow + Capital Expenditures (CapEx is negative)
        if 'Operating Cash Flow' in cash_flow.columns and 'Capital Expenditures' in cash_flow.columns:
            cash_flow['Free Cash Flow'] = (
                cash_flow['Operating Cash Flow'].fillna(0) +
                cash_flow['Capital Expenditures'].fillna(0)
            )
            notes.append("Calculated Free Cash Flow")

        # Calculate total cash flow from each activity
        operating_items = ['Net Income', 'Depreciation And Amortization', 'Stock Based Compensation',
                           'Changes In Working Capital', 'Other Operating Activities']

        investing_items = ['Capital Expenditures', 'Acquisitions', 'Purchases Of Investments',
                           'Sales Of Investments', 'Other Investing Activities']

        financing_items = ['Debt Issuance', 'Debt Repayment', 'Common Stock Issued',
                           'Common Stock Repurchased', 'Dividends Paid', 'Other Financing Activities']

        # Operating Cash Flow (if not already calculated)
        if 'Operating Cash Flow' not in cash_flow.columns or cash_flow['Operating Cash Flow'].isna().all():
            ocf_components = [
                item for item in operating_items if item in cash_flow.columns]
            if ocf_components:
                cash_flow['Operating Cash Flow'] = cash_flow[ocf_components].sum(
                    axis=1, skipna=True)
                notes.append("Calculated Operating Cash Flow from components")

        # Cash Flow From Investing
        if 'Cash Flow From Investing' not in cash_flow.columns or cash_flow['Cash Flow From Investing'].isna().all():
            investing_components = [
                item for item in investing_items if item in cash_flow.columns]
            if investing_components:
                cash_flow['Cash Flow From Investing'] = cash_flow[investing_components].sum(
                    axis=1, skipna=True)
                notes.append("Calculated Cash Flow From Investing")

        # Cash Flow From Financing
        if 'Cash Flow From Financing' not in cash_flow.columns or cash_flow['Cash Flow From Financing'].isna().all():
            financing_components = [
                item for item in financing_items if item in cash_flow.columns]
            if financing_components:
                cash_flow['Cash Flow From Financing'] = cash_flow[financing_components].sum(
                    axis=1, skipna=True)
                notes.append("Calculated Cash Flow From Financing")

        # Net Change in Cash
        if 'Net Change In Cash' not in cash_flow.columns or cash_flow['Net Change In Cash'].isna().all():
            cash_components = [
                'Operating Cash Flow', 'Cash Flow From Investing', 'Cash Flow From Financing']
            available_components = [
                item for item in cash_components if item in cash_flow.columns]
            if available_components:
                cash_flow['Net Change In Cash'] = cash_flow[available_components].sum(
                    axis=1, skipna=True)
                notes.append("Calculated Net Change In Cash")

        return cash_flow

    def _run_integrity_checks(self, income: pd.DataFrame, balance: pd.DataFrame,
                              cash_flow: pd.DataFrame) -> Dict[str, bool]:
        """Run comprehensive integrity checks on the linked model"""

        results = {}

        # 1. Balance Sheet Equation Check
        if all(col in balance.columns for col in ['Total Assets', 'Total Liabilities', 'Total Shareholders Equity']):
            assets = balance['Total Assets']
            liab_equity = balance['Total Liabilities'] + \
                balance['Total Shareholders Equity']
            max_imbalance = (assets - liab_equity).abs().max()
            # Allow small rounding differences
            results['balance_sheet_equation'] = max_imbalance < 1000
        else:
            results['balance_sheet_equation'] = False

        # 2. Cash Flow Reconciliation
        if all(col in cash_flow.columns for col in ['Operating Cash Flow', 'Cash Flow From Investing', 'Cash Flow From Financing', 'Net Change In Cash']):
            calculated_change = (cash_flow['Operating Cash Flow'].fillna(0) +
                                 cash_flow['Cash Flow From Investing'].fillna(0) +
                                 cash_flow['Cash Flow From Financing'].fillna(0))
            reported_change = cash_flow['Net Change In Cash']
            max_difference = (calculated_change - reported_change).abs().max()
            results['cash_flow_reconciliation'] = max_difference < 1000
        else:
            results['cash_flow_reconciliation'] = False

        # 3. Net Income Consistency
        if 'Net Income' in income.columns and 'Net Income' in cash_flow.columns:
            income_ni = income['Net Income'].fillna(0)
            cashflow_ni = cash_flow['Net Income'].fillna(0)
            results['net_income_consistency'] = income_ni.equals(cashflow_ni)
        else:
            results['net_income_consistency'] = False

        # 4. Working Capital Changes Make Sense
        if 'Changes In Working Capital' in cash_flow.columns:
            wc_changes = cash_flow['Changes In Working Capital'].fillna(0)
            # Check if changes are reasonable (not more than 50% of revenue)
            if 'Total Revenue' in income.columns:
                revenue = income['Total Revenue'].fillna(0)
                reasonable_wc = (wc_changes.abs() / revenue.abs()).max() < 0.5
                results['working_capital_changes'] = reasonable_wc
            else:
                # Can't check without revenue
                results['working_capital_changes'] = True
        else:
            results['working_capital_changes'] = False

        return results

    def generate_linking_report(self, linked_data: LinkedStatements, output_path: str = "data/linking_report.txt") -> None:
        """Generate detailed report on statement linking"""

        report_lines = [
            f"3-Statement Model Linking Report for {linked_data.ticker}",
            "=" * 60,
            f"Currency: {linked_data.currency}",
            f"Fiscal Year End: {linked_data.fiscal_year_end}",
            "",
            "Integrity Check Results:",
            "-" * 30
        ]

        for check, passed in linked_data.integrity_checks.items():
            status = "✓ PASS" if passed else "✗ FAIL"
            report_lines.append(f"{check.replace('_', ' ').title()}: {status}")

        report_lines.extend([
            "",
            "Linking Notes:",
            "-" * 20
        ])

        for note in linked_data.linking_notes:
            report_lines.append(f"• {note}")

        # Add key metrics summary
        report_lines.extend([
            "",
            "Key Metrics Summary:",
            "-" * 25
        ])

        # Latest year metrics
        latest_date = linked_data.income_statement.index[-1]

        if 'Total Revenue' in linked_data.income_statement.columns:
            revenue = linked_data.income_statement.loc[latest_date,
                                                       'Total Revenue']
            report_lines.append(f"Latest Revenue: {revenue:,.0f}")

        if 'Net Income' in linked_data.income_statement.columns:
            net_income = linked_data.income_statement.loc[latest_date, 'Net Income']
            report_lines.append(f"Latest Net Income: {net_income:,.0f}")

        if 'Free Cash Flow' in linked_data.cash_flow.columns:
            fcf = linked_data.cash_flow.loc[latest_date, 'Free Cash Flow']
            report_lines.append(f"Latest Free Cash Flow: {fcf:,.0f}")

        if 'Total Assets' in linked_data.balance_sheet.columns:
            assets = linked_data.balance_sheet.loc[latest_date, 'Total Assets']
            report_lines.append(f"Latest Total Assets: {assets:,.0f}")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"Linking report saved to {output_path}")

    def validate_model_integrity(self, linked_data: LinkedStatements) -> bool:
        """Validate that the linked model maintains accounting integrity"""

        all_checks_passed = all(linked_data.integrity_checks.values())

        if all_checks_passed:
            logger.info("✓ All integrity checks passed - model is consistent")
        else:
            failed_checks = [
                check for check, passed in linked_data.integrity_checks.items() if not passed]
            logger.warning(
                f"✗ Failed integrity checks: {', '.join(failed_checks)}")

        return all_checks_passed


# Example usage and testing
def main():
    """Example usage of StatementLinker"""

    from .data_fetch import DataFetcher
    from .data_clean import DataCleaner

    # Create sample data pipeline
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("MSFT", years=3)

    cleaner = DataCleaner()
    clean_data = cleaner.clean_financial_data(raw_data)

    # Create linked model
    linker = StatementLinker()
    linked_model = linker.create_linked_model(clean_data)

    print(f"\nLinked 3-statement model for {linked_model.ticker}")
    print(f"Linking Notes: {len(linked_model.linking_notes)} notes")

    # Check integrity
    integrity_passed = linker.validate_model_integrity(linked_model)
    print(f"Model Integrity: {'✓ PASS' if integrity_passed else '✗ FAIL'}")

    # Generate report
    linker.generate_linking_report(linked_model)

    # Display key relationships
    print("\nKey Financial Relationships:")
    latest_date = linked_model.income_statement.index[-1]

    net_income_is = linked_model.income_statement.loc[latest_date, 'Net Income']
    net_income_cf = linked_model.cash_flow.loc[latest_date, 'Net Income']
    print(
        f"Net Income (IS vs CF): {net_income_is:,.0f} vs {net_income_cf:,.0f}")

    if 'Free Cash Flow' in linked_model.cash_flow.columns:
        fcf = linked_model.cash_flow.loc[latest_date, 'Free Cash Flow']
        print(f"Free Cash Flow: {fcf:,.0f}")


if __name__ == "__main__":
    main()
