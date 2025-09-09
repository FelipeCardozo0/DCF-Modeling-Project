"""
Data Cleaning Module

Standardizes and cleans raw financial statement data into consistent formats.
Handles missing values, normalizes line items, and ensures data quality.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import logging
import re
from .data_fetch import FinancialData

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CleanFinancialData:
    """Container for cleaned and standardized financial data"""
    income_statement: pd.DataFrame
    balance_sheet: pd.DataFrame
    cash_flow: pd.DataFrame
    ticker: str
    currency: str
    fiscal_year_end: str
    cleaning_notes: List[str]
    data_quality_score: float  # 0-1 score indicating data completeness


class DataCleaner:
    """
    Cleans and standardizes financial statement data.
    Handles various data sources and formats to create consistent outputs.
    """

    def __init__(self):
        """Initialize DataCleaner with standardized line item mappings"""

        # Standard Income Statement line items (in order)
        self.standard_income_items = [
            'Total Revenue',
            'Cost Of Goods Sold',
            'Gross Profit',
            'Research And Development',
            'Selling General And Administrative',
            'Total Operating Expenses',
            'Operating Income',
            'Interest Income',
            'Interest Expense',
            'Other Income Expense',
            'Income Before Tax',
            'Income Tax Expense',
            'Net Income',
            'Earnings Per Share Basic',
            'Earnings Per Share Diluted',
            'Weighted Average Shares Outstanding',
            'Depreciation And Amortization'
        ]

        # Standard Balance Sheet line items (in order)
        self.standard_balance_items = [
            # Assets
            'Cash And Cash Equivalents',
            'Short Term Investments',
            'Accounts Receivable',
            'Inventory',
            'Prepaid Expenses',
            'Other Current Assets',
            'Total Current Assets',
            'Property Plant Equipment Net',
            'Goodwill',
            'Intangible Assets',
            'Long Term Investments',
            'Other Non Current Assets',
            'Total Assets',

            # Liabilities
            'Accounts Payable',
            'Accrued Liabilities',
            'Short Term Debt',
            'Current Portion Long Term Debt',
            'Other Current Liabilities',
            'Total Current Liabilities',
            'Long Term Debt',
            'Deferred Tax Liabilities',
            'Other Non Current Liabilities',
            'Total Liabilities',

            # Equity
            'Common Stock',
            'Retained Earnings',
            'Accumulated Other Comprehensive Income',
            'Total Shareholders Equity'
        ]

        # Standard Cash Flow line items (in order)
        self.standard_cashflow_items = [
            # Operating Activities
            'Net Income',
            'Depreciation And Amortization',
            'Stock Based Compensation',
            'Deferred Tax',
            'Changes In Accounts Receivable',
            'Changes In Inventory',
            'Changes In Accounts Payable',
            'Changes In Working Capital',
            'Other Operating Activities',
            'Operating Cash Flow',

            # Investing Activities
            'Capital Expenditures',
            'Acquisitions',
            'Purchases Of Investments',
            'Sales Of Investments',
            'Other Investing Activities',
            'Cash Flow From Investing',

            # Financing Activities
            'Debt Issuance',
            'Debt Repayment',
            'Common Stock Issued',
            'Common Stock Repurchased',
            'Dividends Paid',
            'Other Financing Activities',
            'Cash Flow From Financing',

            # Summary
            'Net Change In Cash',
            'Free Cash Flow'
        ]

        # Line item mapping dictionaries for different data sources
        self.line_item_mappings = self._create_line_item_mappings()

    def _create_line_item_mappings(self) -> Dict[str, Dict[str, str]]:
        """Create mappings from various data source formats to standard names"""

        mappings = {
            'yfinance': {
                # Income Statement mappings
                'Total Revenue': ['Total Revenue', 'Revenue', 'Net Sales', 'Sales'],
                'Cost Of Goods Sold': ['Cost Of Revenue', 'Cost Of Goods Sold', 'COGS'],
                'Gross Profit': ['Gross Profit'],
                'Research And Development': ['Research Development', 'Research And Development', 'R&D'],
                'Selling General And Administrative': ['Selling General Administrative', 'SG&A', 'Operating Expenses'],
                'Operating Income': ['Operating Income', 'EBIT', 'Operating Profit'],
                'Interest Expense': ['Interest Expense', 'Interest Paid'],
                'Income Before Tax': ['Pretax Income', 'Income Before Tax', 'EBT'],
                'Income Tax Expense': ['Tax Provision', 'Income Tax Expense', 'Tax Expense'],
                'Net Income': ['Net Income', 'Net Profit', 'Earnings'],

                # Balance Sheet mappings
                'Cash And Cash Equivalents': ['Cash', 'Cash And Cash Equivalents', 'Cash And Short Term Investments'],
                'Accounts Receivable': ['Receivables', 'Accounts Receivable', 'Net Receivables'],
                'Inventory': ['Inventory', 'Inventories'],
                'Total Current Assets': ['Total Current Assets', 'Current Assets'],
                'Property Plant Equipment Net': ['Net PPE', 'Property Plant Equipment', 'PP&E Net'],
                'Total Assets': ['Total Assets', 'Total Assets'],
                'Accounts Payable': ['Payables', 'Accounts Payable'],
                'Short Term Debt': ['Short Long Term Debt', 'Current Debt', 'Short Term Debt'],
                'Total Current Liabilities': ['Total Current Liabilities', 'Current Liabilities'],
                'Long Term Debt': ['Long Term Debt', 'Total Debt', 'Long Term Debt Excluding Current Portion'],
                'Total Liabilities': ['Total Liab', 'Total Liabilities'],
                'Total Shareholders Equity': ['Total Stockholder Equity', 'Stockholders Equity', 'Total Equity'],

                # Cash Flow mappings
                'Operating Cash Flow': ['Total Cash From Operating Activities', 'Operating Cash Flow', 'Cash From Operations'],
                'Capital Expenditures': ['Capital Expenditures', 'CapEx', 'Capital Investments'],
                'Free Cash Flow': ['Free Cash Flow', 'FCF']
            },

            'alpha_vantage': {
                # Add Alpha Vantage specific mappings
                'Total Revenue': ['totalRevenue', 'revenue'],
                'Net Income': ['netIncome', 'earnings'],
                # ... (would expand based on Alpha Vantage API structure)
            }
        }

        return mappings

    def clean_financial_data(self, raw_data: FinancialData, data_source: str = "yfinance") -> CleanFinancialData:
        """
        Main cleaning function that standardizes all financial statements

        Args:
            raw_data: Raw financial data from DataFetcher
            data_source: Source of the data for appropriate mapping

        Returns:
            CleanFinancialData object with standardized statements
        """
        logger.info(f"Cleaning financial data for {raw_data.ticker}")

        cleaning_notes = []

        # Clean each statement
        clean_income = self._clean_income_statement(
            raw_data.income_statement, data_source, cleaning_notes)
        clean_balance = self._clean_balance_sheet(
            raw_data.balance_sheet, data_source, cleaning_notes)
        clean_cashflow = self._clean_cash_flow(
            raw_data.cash_flow, data_source, cleaning_notes)

        # Calculate data quality score
        quality_score = self._calculate_data_quality(
            clean_income, clean_balance, clean_cashflow)

        # Ensure consistency across statements
        clean_income, clean_balance, clean_cashflow = self._ensure_statement_consistency(
            clean_income, clean_balance, clean_cashflow, cleaning_notes
        )

        return CleanFinancialData(
            income_statement=clean_income,
            balance_sheet=clean_balance,
            cash_flow=clean_cashflow,
            ticker=raw_data.ticker,
            currency=raw_data.currency,
            fiscal_year_end=raw_data.fiscal_year_end,
            cleaning_notes=cleaning_notes,
            data_quality_score=quality_score
        )

    def _clean_income_statement(self, df: pd.DataFrame, data_source: str, notes: List[str]) -> pd.DataFrame:
        """Clean and standardize income statement"""

        if df.empty:
            notes.append("Income statement is empty")
            return self._create_empty_standard_statement(self.standard_income_items)

        # Create standardized dataframe
        clean_df = pd.DataFrame(
            index=df.index, columns=self.standard_income_items)

        # Map existing columns to standard names
        mappings = self.line_item_mappings.get(data_source, {})

        for standard_item in self.standard_income_items:
            mapped_value = self._find_and_map_item(
                df, standard_item, mappings, notes)
            if mapped_value is not None:
                clean_df[standard_item] = mapped_value

        # Calculate derived fields
        clean_df = self._calculate_income_derived_fields(clean_df, notes)

        # Handle missing values
        clean_df = self._handle_missing_values(
            clean_df, 'income_statement', notes)

        # Convert to numeric and handle data types
        clean_df = self._standardize_data_types(clean_df, notes)

        return clean_df

    def _clean_balance_sheet(self, df: pd.DataFrame, data_source: str, notes: List[str]) -> pd.DataFrame:
        """Clean and standardize balance sheet"""

        if df.empty:
            notes.append("Balance sheet is empty")
            return self._create_empty_standard_statement(self.standard_balance_items)

        # Create standardized dataframe
        clean_df = pd.DataFrame(
            index=df.index, columns=self.standard_balance_items)

        # Map existing columns to standard names
        mappings = self.line_item_mappings.get(data_source, {})

        for standard_item in self.standard_balance_items:
            mapped_value = self._find_and_map_item(
                df, standard_item, mappings, notes)
            if mapped_value is not None:
                clean_df[standard_item] = mapped_value

        # Calculate derived fields
        clean_df = self._calculate_balance_derived_fields(clean_df, notes)

        # Handle missing values
        clean_df = self._handle_missing_values(
            clean_df, 'balance_sheet', notes)

        # Convert to numeric and handle data types
        clean_df = self._standardize_data_types(clean_df, notes)

        return clean_df

    def _clean_cash_flow(self, df: pd.DataFrame, data_source: str, notes: List[str]) -> pd.DataFrame:
        """Clean and standardize cash flow statement"""

        if df.empty:
            notes.append("Cash flow statement is empty")
            return self._create_empty_standard_statement(self.standard_cashflow_items)

        # Create standardized dataframe
        clean_df = pd.DataFrame(
            index=df.index, columns=self.standard_cashflow_items)

        # Map existing columns to standard names
        mappings = self.line_item_mappings.get(data_source, {})

        for standard_item in self.standard_cashflow_items:
            mapped_value = self._find_and_map_item(
                df, standard_item, mappings, notes)
            if mapped_value is not None:
                clean_df[standard_item] = mapped_value

        # Calculate derived fields
        clean_df = self._calculate_cashflow_derived_fields(clean_df, notes)

        # Handle missing values
        clean_df = self._handle_missing_values(clean_df, 'cash_flow', notes)

        # Convert to numeric and handle data types
        clean_df = self._standardize_data_types(clean_df, notes)

        return clean_df

    def _find_and_map_item(self, df: pd.DataFrame, standard_item: str, mappings: Dict, notes: List[str]) -> Optional[pd.Series]:
        """Find the best matching column for a standard item"""

        possible_names = mappings.get(standard_item, [standard_item])

        for possible_name in possible_names:
            # Try exact match first
            if possible_name in df.columns:
                return df[possible_name]

            # Try case-insensitive match
            for col in df.columns:
                if col.lower() == possible_name.lower():
                    return df[col]

            # Try partial match
            for col in df.columns:
                if possible_name.lower() in col.lower() or col.lower() in possible_name.lower():
                    notes.append(
                        f"Mapped {col} to {standard_item} (partial match)")
                    return df[col]

        return None

    def _calculate_income_derived_fields(self, df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
        """Calculate derived fields in income statement"""

        # Gross Profit = Revenue - COGS
        if pd.isna(df['Gross Profit']).all() and not pd.isna(df['Total Revenue']).all() and not pd.isna(df['Cost Of Goods Sold']).all():
            df['Gross Profit'] = df['Total Revenue'] - df['Cost Of Goods Sold']
            notes.append("Calculated Gross Profit from Revenue - COGS")

        # Operating Income = Gross Profit - Operating Expenses
        if pd.isna(df['Operating Income']).all() and not pd.isna(df['Gross Profit']).all():
            operating_expenses = df[['Research And Development',
                                     'Selling General And Administrative']].sum(axis=1, skipna=True)
            df['Operating Income'] = df['Gross Profit'] - operating_expenses
            notes.append("Calculated Operating Income")

        # Income Before Tax = Operating Income - Interest Expense + Other Income
        if pd.isna(df['Income Before Tax']).all() and not pd.isna(df['Operating Income']).all():
            interest_expense = df['Interest Expense'].fillna(0)
            other_income = df['Other Income Expense'].fillna(0)
            df['Income Before Tax'] = df['Operating Income'] - \
                interest_expense + other_income
            notes.append("Calculated Income Before Tax")

        # Net Income = Income Before Tax - Tax Expense
        if pd.isna(df['Net Income']).all() and not pd.isna(df['Income Before Tax']).all() and not pd.isna(df['Income Tax Expense']).all():
            df['Net Income'] = df['Income Before Tax'] - \
                df['Income Tax Expense']
            notes.append("Calculated Net Income")

        return df

    def _calculate_balance_derived_fields(self, df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
        """Calculate derived fields in balance sheet"""

        # Total Current Assets
        if pd.isna(df['Total Current Assets']).all():
            current_assets = df[['Cash And Cash Equivalents', 'Short Term Investments',
                                 'Accounts Receivable', 'Inventory', 'Prepaid Expenses',
                                 'Other Current Assets']].sum(axis=1, skipna=True)
            df['Total Current Assets'] = current_assets
            notes.append("Calculated Total Current Assets")

        # Total Assets
        if pd.isna(df['Total Assets']).all():
            total_assets = df[['Total Current Assets', 'Property Plant Equipment Net',
                               'Goodwill', 'Intangible Assets', 'Long Term Investments',
                               'Other Non Current Assets']].sum(axis=1, skipna=True)
            df['Total Assets'] = total_assets
            notes.append("Calculated Total Assets")

        # Total Current Liabilities
        if pd.isna(df['Total Current Liabilities']).all():
            current_liab = df[['Accounts Payable', 'Accrued Liabilities', 'Short Term Debt',
                               'Current Portion Long Term Debt', 'Other Current Liabilities']].sum(axis=1, skipna=True)
            df['Total Current Liabilities'] = current_liab
            notes.append("Calculated Total Current Liabilities")

        # Total Liabilities
        if pd.isna(df['Total Liabilities']).all():
            total_liab = df[['Total Current Liabilities', 'Long Term Debt',
                             'Deferred Tax Liabilities', 'Other Non Current Liabilities']].sum(axis=1, skipna=True)
            df['Total Liabilities'] = total_liab
            notes.append("Calculated Total Liabilities")

        # Total Shareholders Equity = Total Assets - Total Liabilities
        if pd.isna(df['Total Shareholders Equity']).all() and not pd.isna(df['Total Assets']).all() and not pd.isna(df['Total Liabilities']).all():
            df['Total Shareholders Equity'] = df['Total Assets'] - \
                df['Total Liabilities']
            notes.append("Calculated Total Shareholders Equity")

        return df

    def _calculate_cashflow_derived_fields(self, df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
        """Calculate derived fields in cash flow statement"""

        # Operating Cash Flow
        if pd.isna(df['Operating Cash Flow']).all() and not pd.isna(df['Net Income']).all():
            ocf_components = df[['Net Income', 'Depreciation And Amortization', 'Stock Based Compensation',
                                 'Deferred Tax', 'Changes In Working Capital', 'Other Operating Activities']].sum(axis=1, skipna=True)
            df['Operating Cash Flow'] = ocf_components
            notes.append("Calculated Operating Cash Flow")

        # Free Cash Flow = Operating Cash Flow + Capital Expenditures (CapEx is negative)
        if pd.isna(df['Free Cash Flow']).all() and not pd.isna(df['Operating Cash Flow']).all() and not pd.isna(df['Capital Expenditures']).all():
            df['Free Cash Flow'] = df['Operating Cash Flow'] + \
                df['Capital Expenditures']  # CapEx should be negative
            notes.append("Calculated Free Cash Flow")

        # Cash Flow From Investing
        if pd.isna(df['Cash Flow From Investing']).all():
            investing_components = df[['Capital Expenditures', 'Acquisitions', 'Purchases Of Investments',
                                       'Sales Of Investments', 'Other Investing Activities']].sum(axis=1, skipna=True)
            df['Cash Flow From Investing'] = investing_components
            notes.append("Calculated Cash Flow From Investing")

        # Cash Flow From Financing
        if pd.isna(df['Cash Flow From Financing']).all():
            financing_components = df[['Debt Issuance', 'Debt Repayment', 'Common Stock Issued',
                                       'Common Stock Repurchased', 'Dividends Paid', 'Other Financing Activities']].sum(axis=1, skipna=True)
            df['Cash Flow From Financing'] = financing_components
            notes.append("Calculated Cash Flow From Financing")

        # Net Change in Cash
        if pd.isna(df['Net Change In Cash']).all():
            df['Net Change In Cash'] = df[['Operating Cash Flow', 'Cash Flow From Investing',
                                           'Cash Flow From Financing']].sum(axis=1, skipna=True)
            notes.append("Calculated Net Change in Cash")

        return df

    def _handle_missing_values(self, df: pd.DataFrame, statement_type: str, notes: List[str]) -> pd.DataFrame:
        """Handle missing values using appropriate strategies"""

        # Count missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()

        if total_missing > 0:
            notes.append(
                f"{statement_type}: {total_missing} missing values found")

        # Strategy 1: Forward fill for time series continuity
        df_filled = df.fillna(method='ffill', limit=1)

        # Strategy 2: Zero fill for certain items (conservative approach)
        zero_fill_items = {
            'income_statement': ['Interest Income', 'Other Income Expense', 'Stock Based Compensation'],
            'balance_sheet': ['Short Term Investments', 'Prepaid Expenses', 'Other Current Assets', 'Other Non Current Assets'],
            'cash_flow': ['Stock Based Compensation', 'Deferred Tax', 'Other Operating Activities']
        }

        items_to_zero = zero_fill_items.get(statement_type, [])
        for item in items_to_zero:
            if item in df_filled.columns:
                df_filled[item] = df_filled[item].fillna(0)

        # Strategy 3: Interpolation for gradual changes
        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
        df_filled[numeric_cols] = df_filled[numeric_cols].interpolate(
            method='linear', limit=2)

        return df_filled

    def _standardize_data_types(self, df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
        """Standardize data types and handle conversion errors"""

        # Convert all columns to numeric, handling errors
        for col in df.columns:
            if df[col].dtype == 'object':
                # Remove common formatting (commas, parentheses for negative numbers, etc.)
                df[col] = df[col].astype(str).str.replace(',', '')
                df[col] = df[col].str.replace('(', '-').str.replace(')', '')
                df[col] = df[col].str.replace('$', '').str.replace('%', '')

                # Convert to numeric
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Ensure all values are in consistent units (assume all in same currency)
        # Handle any remaining data type issues
        df = df.astype(float, errors='ignore')

        return df

    def _ensure_statement_consistency(self, income: pd.DataFrame, balance: pd.DataFrame,
                                      cashflow: pd.DataFrame, notes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Ensure consistency across the three statements"""

        # Align dates across all statements
        common_dates = income.index.intersection(
            balance.index).intersection(cashflow.index)

        if len(common_dates) < len(income.index):
            notes.append(
                f"Aligned statements to {len(common_dates)} common dates")

        income = income.loc[common_dates]
        balance = balance.loc[common_dates]
        cashflow = cashflow.loc[common_dates]

        # Cross-statement consistency checks
        # 1. Net Income should match between Income Statement and Cash Flow
        if 'Net Income' in income.columns and 'Net Income' in cashflow.columns:
            income_ni = income['Net Income'].dropna()
            cashflow_ni = cashflow['Net Income'].dropna()

            if not income_ni.equals(cashflow_ni):
                # Use Income Statement version as primary
                cashflow['Net Income'] = income['Net Income']
                notes.append(
                    "Aligned Net Income between Income Statement and Cash Flow")

        # 2. Ensure balance sheet balances (Assets = Liabilities + Equity)
        if all(col in balance.columns for col in ['Total Assets', 'Total Liabilities', 'Total Shareholders Equity']):
            balance_check = balance['Total Assets'] - (
                balance['Total Liabilities'] + balance['Total Shareholders Equity'])
            imbalance = balance_check.abs().max()

            if imbalance > 1000:  # Allow small rounding differences
                notes.append(
                    f"Balance sheet imbalance detected: max difference = {imbalance:,.0f}")

        return income, balance, cashflow

    def _calculate_data_quality(self, income: pd.DataFrame, balance: pd.DataFrame, cashflow: pd.DataFrame) -> float:
        """Calculate overall data quality score (0-1)"""

        total_expected_items = len(self.standard_income_items) + len(
            self.standard_balance_items) + len(self.standard_cashflow_items)

        # Count non-null values across all statements
        income_completeness = income.notna().sum().sum() / \
            (len(income) * len(income.columns))
        balance_completeness = balance.notna().sum().sum() / \
            (len(balance) * len(balance.columns))
        cashflow_completeness = cashflow.notna().sum().sum() / \
            (len(cashflow) * len(cashflow.columns))

        # Average completeness across statements
        overall_completeness = (
            income_completeness + balance_completeness + cashflow_completeness) / 3

        return min(overall_completeness, 1.0)  # Cap at 1.0

    def _create_empty_standard_statement(self, columns: List[str]) -> pd.DataFrame:
        """Create empty DataFrame with standard structure"""
        return pd.DataFrame(columns=columns)

    def export_cleaning_report(self, clean_data: CleanFinancialData, output_path: str = "data/cleaning_report.txt") -> None:
        """Export detailed cleaning report"""

        report_lines = [
            f"Data Cleaning Report for {clean_data.ticker}",
            "=" * 50,
            f"Currency: {clean_data.currency}",
            f"Fiscal Year End: {clean_data.fiscal_year_end}",
            f"Data Quality Score: {clean_data.data_quality_score:.2%}",
            "",
            "Cleaning Notes:",
            "-" * 20
        ]

        for note in clean_data.cleaning_notes:
            report_lines.append(f"• {note}")

        report_lines.extend([
            "",
            "Statement Dimensions:",
            f"Income Statement: {clean_data.income_statement.shape}",
            f"Balance Sheet: {clean_data.balance_sheet.shape}",
            f"Cash Flow: {clean_data.cash_flow.shape}",
            "",
            "Missing Data Summary:",
            f"Income Statement missing values: {clean_data.income_statement.isnull().sum().sum()}",
            f"Balance Sheet missing values: {clean_data.balance_sheet.isnull().sum().sum()}",
            f"Cash Flow missing values: {clean_data.cash_flow.isnull().sum().sum()}"
        ])

        with open(output_path, 'w') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"Cleaning report saved to {output_path}")


# Example usage and testing
def main():
    """Example usage of DataCleaner"""

    from .data_fetch import DataFetcher

    # Fetch some sample data
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("AAPL", years=3)

    # Clean the data
    cleaner = DataCleaner()
    clean_data = cleaner.clean_financial_data(
        raw_data, data_source="placeholder")

    print(f"\nCleaned data for {clean_data.ticker}")
    print(f"Data Quality Score: {clean_data.data_quality_score:.2%}")
    print(f"Cleaning Notes: {len(clean_data.cleaning_notes)} notes")

    # Display sample cleaned data
    print("\nCleaned Income Statement (last 2 years):")
    print(clean_data.income_statement[[
          'Total Revenue', 'Operating Income', 'Net Income']].tail(2))

    # Export cleaning report
    cleaner.export_cleaning_report(clean_data)


if __name__ == "__main__":
    main()
