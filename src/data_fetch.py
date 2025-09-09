"""
Data Fetcher Module

Handles fetching financial statement data from various APIs (Alpha Vantage, Yahoo Finance, etc.)
Includes placeholder functions when API keys are not available.
"""

import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, date
import yfinance as yf
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FinancialData:
    """Container for raw financial statement data"""
    income_statement: pd.DataFrame
    balance_sheet: pd.DataFrame
    cash_flow: pd.DataFrame
    ticker: str
    currency: str
    fiscal_year_end: str
    last_updated: datetime


class DataFetcher:
    """
    Fetches financial statement data from various sources.
    Supports both API-based and placeholder data generation.
    """

    def __init__(self, api_key: Optional[str] = None, data_source: str = "yfinance"):
        """
        Initialize DataFetcher

        Args:
            api_key: API key for premium data sources (Alpha Vantage, etc.)
            data_source: Data source to use ('yfinance', 'alpha_vantage', 'placeholder')
        """
        self.api_key = api_key
        self.data_source = data_source
        self.base_urls = {
            'alpha_vantage': 'https://www.alphavantage.co/query',
            'yahoo_finance': 'https://query1.finance.yahoo.com/v10/finance/quoteSummary/'
        }

    def fetch_company_data(self, ticker: str, years: int = 5) -> FinancialData:
        """
        Fetch complete financial data for a company

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            years: Number of historical years to fetch

        Returns:
            FinancialData object containing all statements
        """
        logger.info(
            f"Fetching financial data for {ticker} using {self.data_source}")

        if self.data_source == "yfinance":
            return self._fetch_yfinance_data(ticker, years)
        elif self.data_source == "alpha_vantage" and self.api_key:
            return self._fetch_alpha_vantage_data(ticker, years)
        else:
            logger.warning(
                "Using placeholder data - no API key provided or invalid source")
            return self._generate_placeholder_data(ticker, years)

    def _fetch_yfinance_data(self, ticker: str, years: int) -> FinancialData:
        """Fetch data using yfinance (free but limited)"""
        try:
            stock = yf.Ticker(ticker)

            # Get financial statements
            income_stmt = stock.financials.T  # Transpose to have years as rows
            balance_sheet = stock.balance_sheet.T
            cash_flow = stock.cashflow.T

            # Get company info
            info = stock.info
            currency = info.get('currency', 'USD')
            fiscal_year_end = info.get('fiscalYearEnd', 'December')

            # Limit to requested years and ensure chronological order
            income_stmt = income_stmt.head(years).sort_index()
            balance_sheet = balance_sheet.head(years).sort_index()
            cash_flow = cash_flow.head(years).sort_index()

            return FinancialData(
                income_statement=income_stmt,
                balance_sheet=balance_sheet,
                cash_flow=cash_flow,
                ticker=ticker.upper(),
                currency=currency,
                fiscal_year_end=fiscal_year_end,
                last_updated=datetime.now()
            )

        except Exception as e:
            logger.error(
                f"Error fetching yfinance data for {ticker}: {str(e)}")
            return self._generate_placeholder_data(ticker, years)

    def _fetch_alpha_vantage_data(self, ticker: str, years: int) -> FinancialData:
        """Fetch data using Alpha Vantage API (premium)"""
        # TODO: Implement Alpha Vantage API calls
        # This would require specific API endpoints for income statement, balance sheet, cash flow

        statements = {}
        for statement_type in ['INCOME_STATEMENT', 'BALANCE_SHEET', 'CASH_FLOW']:
            url = self.base_urls['alpha_vantage']
            params = {
                'function': statement_type,
                'symbol': ticker,
                'apikey': self.api_key
            }

            try:
                response = requests.get(url, params=params)
                data = response.json()

                # Parse Alpha Vantage response structure
                if 'quarterlyReports' in data:
                    df = pd.DataFrame(data['annualReports'][:years])
                    df.set_index('fiscalDateEnding', inplace=True)
                    df.index = pd.to_datetime(df.index)
                    statements[statement_type] = df
                else:
                    logger.warning(f"No data returned for {statement_type}")

            except Exception as e:
                logger.error(f"Error fetching Alpha Vantage data: {str(e)}")
                return self._generate_placeholder_data(ticker, years)

        return FinancialData(
            income_statement=statements.get(
                'INCOME_STATEMENT', pd.DataFrame()),
            balance_sheet=statements.get('BALANCE_SHEET', pd.DataFrame()),
            cash_flow=statements.get('CASH_FLOW', pd.DataFrame()),
            ticker=ticker.upper(),
            currency='USD',
            fiscal_year_end='December',
            last_updated=datetime.now()
        )

    def _generate_placeholder_data(self, ticker: str, years: int) -> FinancialData:
        """
        Generate realistic placeholder financial data for testing/demo purposes
        Based on typical financial statement structures and relationships
        """
        logger.info(f"Generating placeholder data for {ticker}")

        # Create date index for the years
        current_year = datetime.now().year
        years_list = [current_year - i for i in range(years, 0, -1)]
        date_index = pd.to_datetime([f"{year}-12-31" for year in years_list])

        # Generate base revenue with some growth
        base_revenue = np.random.uniform(
            1_000_000, 10_000_000)  # $1M to $10M base
        growth_rates = np.random.uniform(0.05, 0.15, years)  # 5-15% growth
        revenues = [base_revenue *
                    np.prod(1 + growth_rates[:i+1]) for i in range(years)]

        # Income Statement
        income_data = {}
        for i, year in enumerate(years_list):
            revenue = revenues[i]
            income_data[date_index[i]] = {
                'Total Revenue': revenue,
                'Cost Of Goods Sold': revenue * np.random.uniform(0.4, 0.6),
                'Gross Profit': None,  # Will calculate
                'Research And Development': revenue * np.random.uniform(0.05, 0.15),
                'Selling General And Administrative': revenue * np.random.uniform(0.1, 0.2),
                'Total Operating Expenses': None,
                'Operating Income': None,
                'Interest Expense': revenue * np.random.uniform(0.01, 0.03),
                'Income Before Tax': None,
                'Income Tax Expense': None,
                'Net Income': None
            }

            # Calculate derived fields
            income_data[date_index[i]]['Gross Profit'] = (
                income_data[date_index[i]]['Total Revenue'] -
                income_data[date_index[i]]['Cost Of Goods Sold']
            )

            income_data[date_index[i]]['Total Operating Expenses'] = (
                income_data[date_index[i]]['Research And Development'] +
                income_data[date_index[i]
                            ]['Selling General And Administrative']
            )

            income_data[date_index[i]]['Operating Income'] = (
                income_data[date_index[i]]['Gross Profit'] -
                income_data[date_index[i]]['Total Operating Expenses']
            )

            income_data[date_index[i]]['Income Before Tax'] = (
                income_data[date_index[i]]['Operating Income'] -
                income_data[date_index[i]]['Interest Expense']
            )

            tax_rate = np.random.uniform(0.15, 0.25)
            income_data[date_index[i]]['Income Tax Expense'] = (
                income_data[date_index[i]]['Income Before Tax'] * tax_rate
            )

            income_data[date_index[i]]['Net Income'] = (
                income_data[date_index[i]]['Income Before Tax'] -
                income_data[date_index[i]]['Income Tax Expense']
            )

        income_df = pd.DataFrame(income_data).T

        # Balance Sheet
        balance_data = {}
        for i, year in enumerate(years_list):
            revenue = revenues[i]
            balance_data[date_index[i]] = {
                # Assets
                'Cash And Cash Equivalents': revenue * np.random.uniform(0.1, 0.3),
                'Accounts Receivable': revenue * np.random.uniform(0.08, 0.15),
                'Inventory': revenue * np.random.uniform(0.05, 0.12),
                'Total Current Assets': None,
                'Property Plant Equipment Net': revenue * np.random.uniform(0.3, 0.8),
                'Goodwill': revenue * np.random.uniform(0.1, 0.4),
                'Intangible Assets': revenue * np.random.uniform(0.05, 0.2),
                'Total Assets': None,

                # Liabilities
                'Accounts Payable': revenue * np.random.uniform(0.05, 0.12),
                'Short Term Debt': revenue * np.random.uniform(0.02, 0.08),
                'Total Current Liabilities': None,
                'Long Term Debt': revenue * np.random.uniform(0.1, 0.4),
                'Total Liabilities': None,

                # Equity
                'Common Stock': revenue * np.random.uniform(0.01, 0.05),
                'Retained Earnings': None,
                'Total Shareholders Equity': None
            }

            # Calculate derived fields
            balance_data[date_index[i]]['Total Current Assets'] = (
                balance_data[date_index[i]]['Cash And Cash Equivalents'] +
                balance_data[date_index[i]]['Accounts Receivable'] +
                balance_data[date_index[i]]['Inventory']
            )

            balance_data[date_index[i]]['Total Assets'] = (
                balance_data[date_index[i]]['Total Current Assets'] +
                balance_data[date_index[i]]['Property Plant Equipment Net'] +
                balance_data[date_index[i]]['Goodwill'] +
                balance_data[date_index[i]]['Intangible Assets']
            )

            balance_data[date_index[i]]['Total Current Liabilities'] = (
                balance_data[date_index[i]]['Accounts Payable'] +
                balance_data[date_index[i]]['Short Term Debt']
            )

            balance_data[date_index[i]]['Total Liabilities'] = (
                balance_data[date_index[i]]['Total Current Liabilities'] +
                balance_data[date_index[i]]['Long Term Debt']
            )

            balance_data[date_index[i]]['Total Shareholders Equity'] = (
                balance_data[date_index[i]]['Total Assets'] -
                balance_data[date_index[i]]['Total Liabilities']
            )

            balance_data[date_index[i]]['Retained Earnings'] = (
                balance_data[date_index[i]]['Total Shareholders Equity'] -
                balance_data[date_index[i]]['Common Stock']
            )

        balance_df = pd.DataFrame(balance_data).T

        # Cash Flow Statement
        cashflow_data = {}
        for i, year in enumerate(years_list):
            net_income = income_data[date_index[i]]['Net Income']
            revenue = revenues[i]

            cashflow_data[date_index[i]] = {
                'Net Income': net_income,
                'Depreciation And Amortization': revenue * np.random.uniform(0.03, 0.08),
                'Changes In Working Capital': revenue * np.random.uniform(-0.05, 0.05),
                'Operating Cash Flow': None,
                'Capital Expenditures': revenue * np.random.uniform(-0.05, -0.15),
                'Free Cash Flow': None,
                'Debt Financing': revenue * np.random.uniform(-0.02, 0.02),
                'Equity Financing': revenue * np.random.uniform(-0.01, 0.01),
                'Cash Flow From Financing': None,
                'Net Change In Cash': None
            }

            # Calculate derived fields
            cashflow_data[date_index[i]]['Operating Cash Flow'] = (
                cashflow_data[date_index[i]]['Net Income'] +
                cashflow_data[date_index[i]]['Depreciation And Amortization'] +
                cashflow_data[date_index[i]]['Changes In Working Capital']
            )

            cashflow_data[date_index[i]]['Free Cash Flow'] = (
                cashflow_data[date_index[i]]['Operating Cash Flow'] +
                cashflow_data[date_index[i]]['Capital Expenditures']
            )

            cashflow_data[date_index[i]]['Cash Flow From Financing'] = (
                cashflow_data[date_index[i]]['Debt Financing'] +
                cashflow_data[date_index[i]]['Equity Financing']
            )

            cashflow_data[date_index[i]]['Net Change In Cash'] = (
                cashflow_data[date_index[i]]['Operating Cash Flow'] +
                cashflow_data[date_index[i]]['Capital Expenditures'] +
                cashflow_data[date_index[i]]['Cash Flow From Financing']
            )

        cashflow_df = pd.DataFrame(cashflow_data).T

        return FinancialData(
            income_statement=income_df,
            balance_sheet=balance_df,
            cash_flow=cashflow_df,
            ticker=ticker.upper(),
            currency='USD',
            fiscal_year_end='December',
            last_updated=datetime.now()
        )

    def save_raw_data(self, financial_data: FinancialData, output_dir: str = "data/raw") -> None:
        """Save raw financial data to CSV files"""
        import os

        os.makedirs(output_dir, exist_ok=True)

        ticker = financial_data.ticker
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save each statement
        financial_data.income_statement.to_csv(
            f"{output_dir}/{ticker}_income_statement_{timestamp}.csv"
        )
        financial_data.balance_sheet.to_csv(
            f"{output_dir}/{ticker}_balance_sheet_{timestamp}.csv"
        )
        financial_data.cash_flow.to_csv(
            f"{output_dir}/{ticker}_cash_flow_{timestamp}.csv"
        )

        # Save metadata
        metadata = {
            'ticker': financial_data.ticker,
            'currency': financial_data.currency,
            'fiscal_year_end': financial_data.fiscal_year_end,
            'last_updated': financial_data.last_updated.isoformat(),
            'data_source': self.data_source
        }

        import json
        with open(f"{output_dir}/{ticker}_metadata_{timestamp}.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Raw data saved to {output_dir} for {ticker}")


# Example usage and testing functions
def main():
    """Example usage of DataFetcher"""

    # Initialize fetcher
    # Use placeholder for demo
    fetcher = DataFetcher(data_source="placeholder")

    # Fetch data for Apple
    apple_data = fetcher.fetch_company_data("AAPL", years=5)

    print(f"\nFetched data for {apple_data.ticker}")
    print(f"Currency: {apple_data.currency}")
    print(f"Fiscal Year End: {apple_data.fiscal_year_end}")
    print(f"Last Updated: {apple_data.last_updated}")

    print(f"\nIncome Statement shape: {apple_data.income_statement.shape}")
    print(f"Balance Sheet shape: {apple_data.balance_sheet.shape}")
    print(f"Cash Flow shape: {apple_data.cash_flow.shape}")

    # Display sample data
    print("\nSample Income Statement (latest 2 years):")
    print(apple_data.income_statement[['Total Revenue', 'Net Income']].tail(2))

    # Save raw data
    fetcher.save_raw_data(apple_data)


if __name__ == "__main__":
    main()
