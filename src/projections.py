"""
Projections Module

Generates financial projections based on user-defined assumptions.
Includes revenue growth, margin assumptions, CapEx, working capital, and debt modeling.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
import logging
from datetime import datetime, date
from .statement_linker import LinkedStatements

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ProjectionAssumptions:
    """Container for all projection assumptions"""

    # Revenue assumptions
    revenue_growth_rates: List[float] = field(
        default_factory=lambda: [0.05, 0.04, 0.03, 0.03, 0.02])

    # Profitability assumptions (as % of revenue)
    gross_margin: List[float] = field(
        default_factory=lambda: [0.65, 0.65, 0.64, 0.64, 0.63])
    operating_margin: List[float] = field(
        default_factory=lambda: [0.25, 0.25, 0.24, 0.24, 0.23])
    tax_rate: List[float] = field(default_factory=lambda: [
                                  0.21, 0.21, 0.21, 0.21, 0.21])

    # Investment assumptions (as % of revenue)
    capex_percent: List[float] = field(
        default_factory=lambda: [0.04, 0.04, 0.04, 0.04, 0.04])
    rd_percent: List[float] = field(default_factory=lambda: [
                                    0.12, 0.12, 0.11, 0.11, 0.10])

    # Working capital assumptions (as % of revenue)
    accounts_receivable_days: List[float] = field(
        default_factory=lambda: [45, 45, 44, 44, 43])
    inventory_days: List[float] = field(
        default_factory=lambda: [30, 30, 29, 29, 28])
    accounts_payable_days: List[float] = field(
        default_factory=lambda: [35, 35, 36, 36, 37])

    # Financing assumptions
    target_debt_to_equity: float = 0.3
    dividend_payout_ratio: List[float] = field(
        default_factory=lambda: [0.25, 0.25, 0.25, 0.25, 0.25])

    # Other assumptions
    depreciation_percent: List[float] = field(
        default_factory=lambda: [0.05, 0.05, 0.05, 0.05, 0.05])
    share_buyback_percent: List[float] = field(
        default_factory=lambda: [0.02, 0.02, 0.02, 0.02, 0.02])

    # Terminal assumptions
    terminal_growth_rate: float = 0.025
    projection_years: int = 5


@dataclass
class ProjectedStatements:
    """Container for projected financial statements"""
    income_statement: pd.DataFrame
    balance_sheet: pd.DataFrame
    cash_flow: pd.DataFrame
    assumptions: ProjectionAssumptions
    ticker: str
    currency: str
    base_year: int
    projection_notes: List[str]


class ProjectionEngine:
    """
    Generates financial projections based on assumptions.
    Creates forward-looking 3-statement model with consistent accounting.
    """

    def __init__(self):
        """Initialize ProjectionEngine"""
        pass

    def project_statements(self, historical_data: LinkedStatements,
                           assumptions: ProjectionAssumptions) -> ProjectedStatements:
        """
        Create projected financial statements based on assumptions

        Args:
            historical_data: Historical linked statements
            assumptions: Projection assumptions

        Returns:
            ProjectedStatements with forecasted financials
        """
        logger.info(
            f"Generating {assumptions.projection_years}-year projections for {historical_data.ticker}")

        projection_notes = []

        # Get base year (most recent historical year)
        base_year = historical_data.income_statement.index[-1].year
        base_data = self._extract_base_year_data(
            historical_data, projection_notes)

        # Create projection years
        projection_years = list(
            range(base_year + 1, base_year + assumptions.projection_years + 1))
        projection_dates = pd.to_datetime(
            [f"{year}-12-31" for year in projection_years])

        # Project each statement
        projected_income = self._project_income_statement(
            base_data, assumptions, projection_dates, projection_notes)
        projected_balance = self._project_balance_sheet(
            base_data, projected_income, assumptions, projection_dates, projection_notes)
        projected_cashflow = self._project_cash_flow(
            base_data, projected_income, projected_balance, assumptions, projection_dates, projection_notes)

        # Ensure consistency across projected statements
        projected_income, projected_balance, projected_cashflow = self._ensure_projection_consistency(
            projected_income, projected_balance, projected_cashflow, projection_notes
        )

        return ProjectedStatements(
            income_statement=projected_income,
            balance_sheet=projected_balance,
            cash_flow=projected_cashflow,
            assumptions=assumptions,
            ticker=historical_data.ticker,
            currency=historical_data.currency,
            base_year=base_year,
            projection_notes=projection_notes
        )

    def _extract_base_year_data(self, historical_data: LinkedStatements, notes: List[str]) -> Dict[str, float]:
        """Extract base year data for projections"""

        base_date = historical_data.income_statement.index[-1]
        notes.append(f"Using {base_date.year} as base year for projections")

        base_data = {}

        # Income statement base data
        income_base = historical_data.income_statement.loc[base_date]
        for item in income_base.index:
            if pd.notna(income_base[item]):
                base_data[f"base_{item.lower().replace(' ', '_')}"] = income_base[item]

        # Balance sheet base data
        balance_base = historical_data.balance_sheet.loc[base_date]
        for item in balance_base.index:
            if pd.notna(balance_base[item]):
                base_data[f"base_{item.lower().replace(' ', '_')}"] = balance_base[item]

        # Cash flow base data
        cashflow_base = historical_data.cash_flow.loc[base_date]
        for item in cashflow_base.index:
            if pd.notna(cashflow_base[item]):
                base_data[f"base_{item.lower().replace(' ', '_')}"] = cashflow_base[item]

        return base_data

    def _project_income_statement(self, base_data: Dict[str, float], assumptions: ProjectionAssumptions,
                                  projection_dates: pd.DatetimeIndex, notes: List[str]) -> pd.DataFrame:
        """Project income statement based on assumptions"""

        # Initialize projected income statement
        income_items = [
            'Total Revenue', 'Cost Of Goods Sold', 'Gross Profit',
            'Research And Development', 'Selling General And Administrative', 'Total Operating Expenses',
            'Operating Income', 'Interest Income', 'Interest Expense', 'Other Income Expense',
            'Income Before Tax', 'Income Tax Expense', 'Net Income',
            'Depreciation And Amortization', 'Earnings Per Share Basic', 'Weighted Average Shares Outstanding'
        ]

        projected_income = pd.DataFrame(
            index=projection_dates, columns=income_items, dtype=float)

        # Get base revenue
        base_revenue = base_data.get('base_total_revenue', 1000000)

        for i, date in enumerate(projection_dates):
            year_idx = i  # 0-based index for assumption arrays

            # Revenue projection
            if i == 0:
                revenue = base_revenue * \
                    (1 + assumptions.revenue_growth_rates[year_idx])
            else:
                prev_revenue = projected_income.iloc[i-1]['Total Revenue']
                revenue = prev_revenue * \
                    (1 + assumptions.revenue_growth_rates[year_idx])

            projected_income.loc[date, 'Total Revenue'] = revenue

            # Cost of Goods Sold (based on gross margin)
            gross_margin = assumptions.gross_margin[year_idx]
            cogs = revenue * (1 - gross_margin)
            projected_income.loc[date, 'Cost Of Goods Sold'] = cogs
            projected_income.loc[date, 'Gross Profit'] = revenue - cogs

            # Operating expenses
            rd_expense = revenue * assumptions.rd_percent[year_idx]
            projected_income.loc[date, 'Research And Development'] = rd_expense

            # SG&A calculated to achieve target operating margin
            operating_margin = assumptions.operating_margin[year_idx]
            target_operating_income = revenue * operating_margin
            sga_expense = projected_income.loc[date,
                                               'Gross Profit'] - rd_expense - target_operating_income
            projected_income.loc[date, 'Selling General And Administrative'] = max(
                sga_expense, 0)

            projected_income.loc[date, 'Total Operating Expenses'] = rd_expense + \
                projected_income.loc[date,
                                     'Selling General And Administrative']
            projected_income.loc[date,
                                 'Operating Income'] = target_operating_income

            # Interest and other income/expenses
            # Simple assumption: interest expense based on debt levels (calculated later)
            base_interest_expense = base_data.get('base_interest_expense', 0)
            # Slight growth
            projected_income.loc[date,
                                 'Interest Expense'] = base_interest_expense * 1.02 ** (i + 1)
            projected_income.loc[date, 'Interest Income'] = base_data.get(
                'base_interest_income', 0)
            projected_income.loc[date, 'Other Income Expense'] = base_data.get(
                'base_other_income_expense', 0)

            # Income before tax
            ebit = projected_income.loc[date, 'Operating Income']
            interest_net = (projected_income.loc[date, 'Interest Income'] -
                            projected_income.loc[date, 'Interest Expense'])
            other_income = projected_income.loc[date, 'Other Income Expense']

            projected_income.loc[date, 'Income Before Tax'] = ebit + \
                interest_net + other_income

            # Tax expense
            tax_rate = assumptions.tax_rate[year_idx]
            tax_expense = projected_income.loc[date,
                                               'Income Before Tax'] * tax_rate
            projected_income.loc[date, 'Income Tax Expense'] = tax_expense

            # Net income
            projected_income.loc[date, 'Net Income'] = (projected_income.loc[date, 'Income Before Tax'] -
                                                        tax_expense)

            # Depreciation
            depreciation = revenue * assumptions.depreciation_percent[year_idx]
            projected_income.loc[date,
                                 'Depreciation And Amortization'] = depreciation

            # Shares and EPS (simplified)
            base_shares = base_data.get(
                'base_weighted_average_shares_outstanding', 1000000)
            # Assume share count decreases due to buybacks
            shares_outstanding = base_shares * \
                (1 - assumptions.share_buyback_percent[year_idx]) ** (i + 1)
            projected_income.loc[date,
                                 'Weighted Average Shares Outstanding'] = shares_outstanding
            projected_income.loc[date, 'Earnings Per Share Basic'] = (projected_income.loc[date, 'Net Income'] /
                                                                      shares_outstanding)

        notes.append(
            "Projected income statement with revenue growth and margin assumptions")
        return projected_income

    def _project_balance_sheet(self, base_data: Dict[str, float], projected_income: pd.DataFrame,
                               assumptions: ProjectionAssumptions, projection_dates: pd.DatetimeIndex,
                               notes: List[str]) -> pd.DataFrame:
        """Project balance sheet based on income projections and assumptions"""

        balance_items = [
            # Assets
            'Cash And Cash Equivalents', 'Short Term Investments', 'Accounts Receivable', 'Inventory',
            'Prepaid Expenses', 'Other Current Assets', 'Total Current Assets',
            'Property Plant Equipment Net', 'Goodwill', 'Intangible Assets', 'Long Term Investments',
            'Other Non Current Assets', 'Total Assets',

            # Liabilities
            'Accounts Payable', 'Accrued Liabilities', 'Short Term Debt', 'Current Portion Long Term Debt',
            'Other Current Liabilities', 'Total Current Liabilities',
            'Long Term Debt', 'Deferred Tax Liabilities', 'Other Non Current Liabilities', 'Total Liabilities',

            # Equity
            'Common Stock', 'Retained Earnings', 'Accumulated Other Comprehensive Income', 'Total Shareholders Equity'
        ]

        projected_balance = pd.DataFrame(
            index=projection_dates, columns=balance_items, dtype=float)

        # Get base balance sheet values
        base_cash = base_data.get('base_cash_and_cash_equivalents', 100000)
        base_ppe = base_data.get('base_property_plant_equipment_net', 500000)
        base_retained_earnings = base_data.get(
            'base_retained_earnings', 200000)

        for i, date in enumerate(projection_dates):
            year_idx = i
            revenue = projected_income.loc[date, 'Total Revenue']
            net_income = projected_income.loc[date, 'Net Income']
            depreciation = projected_income.loc[date,
                                                'Depreciation And Amortization']

            # Working Capital Items (based on days assumptions)
            ar_days = assumptions.accounts_receivable_days[year_idx]
            inventory_days = assumptions.inventory_days[year_idx]
            ap_days = assumptions.accounts_payable_days[year_idx]

            projected_balance.loc[date,
                                  'Accounts Receivable'] = revenue * (ar_days / 365)
            # Assume COGS is 70% of revenue
            projected_balance.loc[date, 'Inventory'] = revenue * \
                (inventory_days / 365) * 0.7
            # Assume AP is 50% of revenue
            projected_balance.loc[date,
                                  'Accounts Payable'] = revenue * (ap_days / 365) * 0.5

            # Other current assets and liabilities (simple growth)
            projected_balance.loc[date, 'Short Term Investments'] = base_data.get(
                'base_short_term_investments', 0)
            # 1% of revenue
            projected_balance.loc[date, 'Prepaid Expenses'] = revenue * 0.01
            # 2% of revenue
            projected_balance.loc[date,
                                  'Other Current Assets'] = revenue * 0.02
            # 3% of revenue
            projected_balance.loc[date, 'Accrued Liabilities'] = revenue * 0.03
            # 1% of revenue
            projected_balance.loc[date,
                                  'Other Current Liabilities'] = revenue * 0.01

            # Total current assets and liabilities
            current_assets = (projected_balance.loc[date, 'Accounts Receivable'] +
                              projected_balance.loc[date, 'Inventory'] +
                              projected_balance.loc[date, 'Prepaid Expenses'] +
                              projected_balance.loc[date, 'Other Current Assets'])

            current_liabilities = (projected_balance.loc[date, 'Accounts Payable'] +
                                   projected_balance.loc[date, 'Accrued Liabilities'] +
                                   projected_balance.loc[date, 'Other Current Liabilities'])

            # Property, Plant & Equipment
            capex = revenue * assumptions.capex_percent[year_idx]
            if i == 0:
                ppe = base_ppe + capex - depreciation
            else:
                prev_ppe = projected_balance.iloc[i -
                                                  1]['Property Plant Equipment Net']
                ppe = prev_ppe + capex - depreciation

            projected_balance.loc[date, 'Property Plant Equipment Net'] = ppe

            # Other non-current assets (assume stable)
            projected_balance.loc[date, 'Goodwill'] = base_data.get(
                'base_goodwill', 0)
            projected_balance.loc[date, 'Intangible Assets'] = base_data.get(
                'base_intangible_assets', 0)
            projected_balance.loc[date, 'Long Term Investments'] = base_data.get(
                'base_long_term_investments', 0)
            projected_balance.loc[date, 'Other Non Current Assets'] = base_data.get(
                'base_other_non_current_assets', 0)

            # Debt and financing
            base_debt = base_data.get('base_long_term_debt', 100000)
            # Assume stable for now
            projected_balance.loc[date, 'Long Term Debt'] = base_debt
            projected_balance.loc[date, 'Short Term Debt'] = base_data.get(
                'base_short_term_debt', 0)
            projected_balance.loc[date, 'Current Portion Long Term Debt'] = base_data.get(
                'base_current_portion_long_term_debt', 0)

            # Other liabilities
            projected_balance.loc[date, 'Deferred Tax Liabilities'] = base_data.get(
                'base_deferred_tax_liabilities', 0)
            projected_balance.loc[date, 'Other Non Current Liabilities'] = base_data.get(
                'base_other_non_current_liabilities', 0)

            # Equity
            projected_balance.loc[date, 'Common Stock'] = base_data.get(
                'base_common_stock', 10000)

            # Retained earnings (cumulative)
            if i == 0:
                # Add net income, subtract dividends
                dividends = net_income * \
                    assumptions.dividend_payout_ratio[year_idx]
                projected_balance.loc[date,
                                      'Retained Earnings'] = base_retained_earnings + net_income - dividends
            else:
                prev_re = projected_balance.iloc[i-1]['Retained Earnings']
                dividends = net_income * \
                    assumptions.dividend_payout_ratio[year_idx]
                projected_balance.loc[date,
                                      'Retained Earnings'] = prev_re + net_income - dividends

            projected_balance.loc[date, 'Accumulated Other Comprehensive Income'] = base_data.get(
                'base_accumulated_other_comprehensive_income', 0)

            # Calculate totals
            total_current_liab = (current_liabilities +
                                  projected_balance.loc[date, 'Short Term Debt'] +
                                  projected_balance.loc[date, 'Current Portion Long Term Debt'])

            total_liabilities = (total_current_liab +
                                 projected_balance.loc[date, 'Long Term Debt'] +
                                 projected_balance.loc[date, 'Deferred Tax Liabilities'] +
                                 projected_balance.loc[date, 'Other Non Current Liabilities'])

            total_equity = (projected_balance.loc[date, 'Common Stock'] +
                            projected_balance.loc[date, 'Retained Earnings'] +
                            projected_balance.loc[date, 'Accumulated Other Comprehensive Income'])

            total_assets = (current_assets +
                            projected_balance.loc[date, 'Property Plant Equipment Net'] +
                            projected_balance.loc[date, 'Goodwill'] +
                            projected_balance.loc[date, 'Intangible Assets'] +
                            projected_balance.loc[date, 'Long Term Investments'] +
                            projected_balance.loc[date, 'Other Non Current Assets'])

            # Cash is the plug to balance the balance sheet
            cash_plug = total_liabilities + total_equity - \
                (total_assets - current_assets) - (current_assets - base_cash)
            projected_balance.loc[date, 'Cash And Cash Equivalents'] = max(
                cash_plug, 0)

            # Recalculate totals with cash
            current_assets = (projected_balance.loc[date, 'Cash And Cash Equivalents'] +
                              projected_balance.loc[date, 'Accounts Receivable'] +
                              projected_balance.loc[date, 'Inventory'] +
                              projected_balance.loc[date, 'Prepaid Expenses'] +
                              projected_balance.loc[date, 'Other Current Assets'])

            total_assets = (current_assets +
                            projected_balance.loc[date, 'Property Plant Equipment Net'] +
                            projected_balance.loc[date, 'Goodwill'] +
                            projected_balance.loc[date, 'Intangible Assets'] +
                            projected_balance.loc[date, 'Long Term Investments'] +
                            projected_balance.loc[date, 'Other Non Current Assets'])

            # Set totals
            projected_balance.loc[date,
                                  'Total Current Assets'] = current_assets
            projected_balance.loc[date,
                                  'Total Current Liabilities'] = total_current_liab
            projected_balance.loc[date, 'Total Assets'] = total_assets
            projected_balance.loc[date,
                                  'Total Liabilities'] = total_liabilities
            projected_balance.loc[date,
                                  'Total Shareholders Equity'] = total_equity

        notes.append(
            "Projected balance sheet with working capital and CapEx assumptions")
        return projected_balance

    def _project_cash_flow(self, base_data: Dict[str, float], projected_income: pd.DataFrame,
                           projected_balance: pd.DataFrame, assumptions: ProjectionAssumptions,
                           projection_dates: pd.DatetimeIndex, notes: List[str]) -> pd.DataFrame:
        """Project cash flow statement"""

        cashflow_items = [
            'Net Income', 'Depreciation And Amortization', 'Stock Based Compensation',
            'Changes In Accounts Receivable', 'Changes In Inventory', 'Changes In Accounts Payable',
            'Changes In Working Capital', 'Other Operating Activities', 'Operating Cash Flow',
            'Capital Expenditures', 'Acquisitions', 'Other Investing Activities', 'Cash Flow From Investing',
            'Dividends Paid', 'Common Stock Repurchased', 'Debt Issuance', 'Other Financing Activities',
            'Cash Flow From Financing', 'Net Change In Cash', 'Free Cash Flow'
        ]

        projected_cashflow = pd.DataFrame(
            index=projection_dates, columns=cashflow_items, dtype=float)

        for i, date in enumerate(projection_dates):
            year_idx = i

            # Operating activities
            net_income = projected_income.loc[date, 'Net Income']
            depreciation = projected_income.loc[date,
                                                'Depreciation And Amortization']

            projected_cashflow.loc[date, 'Net Income'] = net_income
            projected_cashflow.loc[date,
                                   'Depreciation And Amortization'] = depreciation

            # Stock-based compensation (simple assumption)
            # 1% of revenue
            stock_comp = projected_income.loc[date, 'Total Revenue'] * 0.01
            projected_cashflow.loc[date,
                                   'Stock Based Compensation'] = stock_comp

            # Working capital changes
            if i == 0:
                # Changes from base year
                base_ar = base_data.get('base_accounts_receivable', 0)
                base_inventory = base_data.get('base_inventory', 0)
                base_ap = base_data.get('base_accounts_payable', 0)

                ar_change = projected_balance.loc[date,
                                                  'Accounts Receivable'] - base_ar
                inventory_change = projected_balance.loc[date,
                                                         'Inventory'] - base_inventory
                ap_change = projected_balance.loc[date,
                                                  'Accounts Payable'] - base_ap
            else:
                # Changes from previous year
                prev_date = projection_dates[i-1]
                ar_change = (projected_balance.loc[date, 'Accounts Receivable'] -
                             projected_balance.loc[prev_date, 'Accounts Receivable'])
                inventory_change = (projected_balance.loc[date, 'Inventory'] -
                                    projected_balance.loc[prev_date, 'Inventory'])
                ap_change = (projected_balance.loc[date, 'Accounts Payable'] -
                             projected_balance.loc[prev_date, 'Accounts Payable'])

            # Increases in assets are uses of cash (negative)
            # Increases in liabilities are sources of cash (positive)
            projected_cashflow.loc[date,
                                   'Changes In Accounts Receivable'] = -ar_change
            projected_cashflow.loc[date,
                                   'Changes In Inventory'] = -inventory_change
            projected_cashflow.loc[date,
                                   'Changes In Accounts Payable'] = ap_change

            total_wc_change = -ar_change - inventory_change + ap_change
            projected_cashflow.loc[date,
                                   'Changes In Working Capital'] = total_wc_change

            # Other operating activities
            projected_cashflow.loc[date, 'Other Operating Activities'] = 0

            # Operating cash flow
            ocf = (net_income + depreciation + stock_comp + total_wc_change)
            projected_cashflow.loc[date, 'Operating Cash Flow'] = ocf

            # Investing activities
            capex = - \
                projected_income.loc[date, 'Total Revenue'] * \
                assumptions.capex_percent[year_idx]
            projected_cashflow.loc[date, 'Capital Expenditures'] = capex
            projected_cashflow.loc[date, 'Acquisitions'] = 0
            projected_cashflow.loc[date, 'Other Investing Activities'] = 0

            cfi = capex
            projected_cashflow.loc[date, 'Cash Flow From Investing'] = cfi

            # Financing activities
            dividends = -net_income * \
                assumptions.dividend_payout_ratio[year_idx]
            share_buybacks = - \
                projected_income.loc[date, 'Total Revenue'] * \
                assumptions.share_buyback_percent[year_idx]

            projected_cashflow.loc[date, 'Dividends Paid'] = dividends
            projected_cashflow.loc[date,
                                   'Common Stock Repurchased'] = share_buybacks
            # Assume no new debt
            projected_cashflow.loc[date, 'Debt Issuance'] = 0
            projected_cashflow.loc[date, 'Other Financing Activities'] = 0

            cff = dividends + share_buybacks
            projected_cashflow.loc[date, 'Cash Flow From Financing'] = cff

            # Net change in cash and free cash flow
            net_change_cash = ocf + cfi + cff
            projected_cashflow.loc[date,
                                   'Net Change In Cash'] = net_change_cash

            free_cash_flow = ocf + capex  # CapEx is already negative
            projected_cashflow.loc[date, 'Free Cash Flow'] = free_cash_flow

        notes.append(
            "Projected cash flow statement with operating, investing, and financing activities")
        return projected_cashflow

    def _ensure_projection_consistency(self, income: pd.DataFrame, balance: pd.DataFrame,
                                       cashflow: pd.DataFrame, notes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Ensure consistency across projected statements"""

        # Ensure net income consistency
        if 'Net Income' in income.columns and 'Net Income' in cashflow.columns:
            cashflow['Net Income'] = income['Net Income']
            notes.append("Ensured Net Income consistency across statements")

        # Check balance sheet equation
        for date in balance.index:
            assets = balance.loc[date, 'Total Assets']
            liab_equity = (balance.loc[date, 'Total Liabilities'] +
                           balance.loc[date, 'Total Shareholders Equity'])

            if abs(assets - liab_equity) > 1000:
                # Adjust cash to balance
                imbalance = assets - liab_equity
                current_cash = balance.loc[date, 'Cash And Cash Equivalents']
                balance.loc[date,
                            'Cash And Cash Equivalents'] = current_cash - imbalance

                # Recalculate totals
                balance.loc[date, 'Total Current Assets'] = (
                    balance.loc[date, 'Cash And Cash Equivalents'] +
                    balance.loc[date, 'Accounts Receivable'] +
                    balance.loc[date, 'Inventory'] +
                    balance.loc[date, 'Prepaid Expenses'] +
                    balance.loc[date, 'Other Current Assets']
                )

                balance.loc[date, 'Total Assets'] = (
                    balance.loc[date, 'Total Current Assets'] +
                    balance.loc[date, 'Property Plant Equipment Net'] +
                    balance.loc[date, 'Goodwill'] +
                    balance.loc[date, 'Intangible Assets'] +
                    balance.loc[date, 'Long Term Investments'] +
                    balance.loc[date, 'Other Non Current Assets']
                )

        return income, balance, cashflow

    def create_scenario_projections(self, historical_data: LinkedStatements,
                                    scenarios: Dict[str, ProjectionAssumptions]) -> Dict[str, ProjectedStatements]:
        """Create multiple scenario projections"""

        scenario_results = {}

        for scenario_name, assumptions in scenarios.items():
            logger.info(f"Creating {scenario_name} scenario projection")
            scenario_results[scenario_name] = self.project_statements(
                historical_data, assumptions)

        return scenario_results

    def generate_projection_summary(self, projections: ProjectedStatements,
                                    output_path: str = "data/projection_summary.txt") -> None:
        """Generate summary report of projections"""

        report_lines = [
            f"Financial Projections Summary for {projections.ticker}",
            "=" * 60,
            f"Base Year: {projections.base_year}",
            f"Projection Years: {projections.assumptions.projection_years}",
            f"Currency: {projections.currency}",
            "",
            "Key Assumptions:",
            "-" * 20,
            f"Revenue Growth (Avg): {np.mean(projections.assumptions.revenue_growth_rates):.1%}",
            f"Operating Margin (Avg): {np.mean(projections.assumptions.operating_margin):.1%}",
            f"Tax Rate (Avg): {np.mean(projections.assumptions.tax_rate):.1%}",
            f"CapEx % (Avg): {np.mean(projections.assumptions.capex_percent):.1%}",
            f"Terminal Growth Rate: {projections.assumptions.terminal_growth_rate:.1%}",
            "",
            "Projection Summary:",
            "-" * 25
        ]

        # Add key metrics for each projection year
        for date in projections.income_statement.index:
            year = date.year
            revenue = projections.income_statement.loc[date, 'Total Revenue']
            net_income = projections.income_statement.loc[date, 'Net Income']
            fcf = projections.cash_flow.loc[date, 'Free Cash Flow']

            report_lines.extend([
                f"\n{year}:",
                f"  Revenue: {revenue:,.0f}",
                f"  Net Income: {net_income:,.0f}",
                f"  Free Cash Flow: {fcf:,.0f}",
                f"  FCF Margin: {fcf/revenue:.1%}"
            ])

        report_lines.extend([
            "",
            "Projection Notes:",
            "-" * 20
        ])

        for note in projections.projection_notes:
            report_lines.append(f"• {note}")

        with open(output_path, 'w') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"Projection summary saved to {output_path}")


# Example usage and testing
def main():
    """Example usage of ProjectionEngine"""

    from .data_fetch import DataFetcher
    from .data_clean import DataCleaner
    from .statement_linker import StatementLinker

    # Create sample historical data
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("GOOGL", years=3)

    cleaner = DataCleaner()
    clean_data = cleaner.clean_financial_data(raw_data)

    linker = StatementLinker()
    historical_data = linker.create_linked_model(clean_data)

    # Create projections
    assumptions = ProjectionAssumptions()
    projection_engine = ProjectionEngine()
    projections = projection_engine.project_statements(
        historical_data, assumptions)

    print(
        f"\nGenerated {assumptions.projection_years}-year projections for {projections.ticker}")
    print(f"Projection Notes: {len(projections.projection_notes)} notes")

    # Display key projection metrics
    print("\nProjected Revenue Growth:")
    for i, date in enumerate(projections.income_statement.index):
        revenue = projections.income_statement.loc[date, 'Total Revenue']
        if i == 0:
            base_revenue = historical_data.income_statement.iloc[-1]['Total Revenue']
            growth = (revenue / base_revenue - 1) * 100
        else:
            prev_revenue = projections.income_statement.iloc[i -
                                                             1]['Total Revenue']
            growth = (revenue / prev_revenue - 1) * 100

        print(f"{date.year}: {revenue:,.0f} ({growth:+.1f}%)")

    # Generate summary report
    projection_engine.generate_projection_summary(projections)


if __name__ == "__main__":
    main()
