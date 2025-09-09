"""
Unit Tests for DCF Valuation Module

Comprehensive tests for DCF calculation logic, WACC computation, and valuation accuracy.
Tests mathematical correctness and edge cases.
"""

from data_fetch import FinancialData
from projections import ProjectedStatements, ProjectionAssumptions
from dcf import DCFValuation, DCFAssumptions, DCFResults
import unittest
import numpy as np
import pandas as pd
from datetime import datetime, date
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))


class TestDCFValuation(unittest.TestCase):
    """Test cases for DCF valuation functionality"""

    def setUp(self):
        """Set up test fixtures"""
        self.dcf_engine = DCFValuation()

        # Create sample projected statements
        self.sample_projections = self._create_sample_projections()

        # Create sample DCF assumptions
        self.sample_dcf_assumptions = DCFAssumptions(
            risk_free_rate=0.025,
            market_risk_premium=0.06,
            beta=1.2,
            cost_of_debt=0.04,
            tax_rate=0.21,
            target_debt_ratio=0.20,
            terminal_growth_rate=0.025,
            shares_outstanding=1_000_000
        )

    def _create_sample_projections(self) -> ProjectedStatements:
        """Create sample projected statements for testing"""

        # Create date index for 5 years
        dates = pd.date_range(start='2024-12-31', periods=5, freq='Y')

        # Income statement
        income_data = {
            'Total Revenue': [1_000_000, 1_100_000, 1_210_000, 1_331_000, 1_464_100],
            'Net Income': [100_000, 110_000, 121_000, 133_100, 146_410],
            'Depreciation And Amortization': [50_000, 55_000, 60_500, 66_550, 73_205]
        }
        income_df = pd.DataFrame(income_data, index=dates)

        # Balance sheet (simplified)
        balance_data = {
            'Total Assets': [2_000_000, 2_200_000, 2_420_000, 2_662_000, 2_928_200],
            'Total Liabilities': [800_000, 880_000, 968_000, 1_064_800, 1_171_280],
            'Total Shareholders Equity': [1_200_000, 1_320_000, 1_452_000, 1_597_200, 1_756_920]
        }
        balance_df = pd.DataFrame(balance_data, index=dates)

        # Cash flow statement
        cashflow_data = {
            'Net Income': [100_000, 110_000, 121_000, 133_100, 146_410],
            'Depreciation And Amortization': [50_000, 55_000, 60_500, 66_550, 73_205],
            'Changes In Working Capital': [-10_000, -11_000, -12_100, -13_310, -14_641],
            'Operating Cash Flow': [140_000, 154_000, 169_400, 186_340, 204_974],
            'Capital Expenditures': [-60_000, -66_000, -72_600, -79_860, -87_846],
            'Free Cash Flow': [80_000, 88_000, 96_800, 106_480, 117_128]
        }
        cashflow_df = pd.DataFrame(cashflow_data, index=dates)

        # Create assumptions
        assumptions = ProjectionAssumptions()

        return ProjectedStatements(
            income_statement=income_df,
            balance_sheet=balance_df,
            cash_flow=cashflow_df,
            assumptions=assumptions,
            ticker='TEST',
            currency='USD',
            base_year=2023,
            projection_notes=[]
        )

    def test_wacc_calculation(self):
        """Test WACC calculation accuracy"""

        # Test basic WACC calculation
        wacc, cost_of_equity, after_tax_cost_of_debt = self.dcf_engine._calculate_wacc(
            self.sample_dcf_assumptions, []
        )

        # Expected calculations:
        # Cost of Equity = 0.025 + 1.2 * 0.06 = 0.097 (9.7%)
        expected_cost_of_equity = 0.025 + (1.2 * 0.06)
        self.assertAlmostEqual(
            cost_of_equity, expected_cost_of_equity, places=4)

        # After-tax Cost of Debt = 0.04 * (1 - 0.21) = 0.0316 (3.16%)
        expected_after_tax_cost_of_debt = 0.04 * (1 - 0.21)
        self.assertAlmostEqual(after_tax_cost_of_debt,
                               expected_after_tax_cost_of_debt, places=4)

        # WACC = 0.8 * 0.097 + 0.2 * 0.0316 = 0.08392 (8.392%)
        expected_wacc = 0.8 * expected_cost_of_equity + \
            0.2 * expected_after_tax_cost_of_debt
        self.assertAlmostEqual(wacc, expected_wacc, places=4)

    def test_discount_factors_calculation(self):
        """Test discount factor calculations"""

        # Test with known WACC
        wacc = 0.10  # 10%
        fcf_years = pd.Index([2024, 2025, 2026, 2027, 2028])

        discount_factors = self.dcf_engine._calculate_discount_factors(
            fcf_years, wacc, [])

        # Expected discount factors (mid-year convention):
        # Year 1: 1 / (1.10)^0.5 = 0.9535
        # Year 2: 1 / (1.10)^1.5 = 0.8668
        # Year 3: 1 / (1.10)^2.5 = 0.7880
        # etc.
        expected_factors = [
            1 / (1.10 ** 0.5),
            1 / (1.10 ** 1.5),
            1 / (1.10 ** 2.5),
            1 / (1.10 ** 3.5),
            1 / (1.10 ** 4.5)
        ]

        for i, expected in enumerate(expected_factors):
            self.assertAlmostEqual(
                discount_factors.iloc[i], expected, places=4)

    def test_terminal_value_calculation(self):
        """Test terminal value calculation"""

        # Mock projections with known final year FCF
        final_fcf = 100_000
        wacc = 0.10
        terminal_growth = 0.03
        forecast_years = 5

        # Modify sample projections
        self.sample_projections.cash_flow.iloc[-1, self.sample_projections.cash_flow.columns.get_loc(
            'Free Cash Flow')] = final_fcf

        terminal_value, pv_terminal_value = self.dcf_engine._calculate_terminal_value(
            self.sample_projections, self.sample_dcf_assumptions, wacc, forecast_years, []
        )

        # Expected terminal value calculation:
        # Terminal FCF = 100,000 * (1 + 0.03) = 103,000
        # Terminal Value = 103,000 / (0.10 - 0.03) = 1,471,429
        expected_terminal_fcf = final_fcf * (1 + terminal_growth)
        expected_terminal_value = expected_terminal_fcf / \
            (wacc - terminal_growth)

        self.assertAlmostEqual(
            terminal_value, expected_terminal_value, places=0)

        # PV of terminal value with mid-year convention
        expected_pv_terminal = expected_terminal_value / \
            (1 + wacc) ** (forecast_years + 0.5)
        self.assertAlmostEqual(
            pv_terminal_value, expected_pv_terminal, places=0)

    def test_free_cash_flow_extraction(self):
        """Test free cash flow extraction from projections"""

        fcf_series = self.dcf_engine._extract_free_cash_flows(
            self.sample_projections, [])

        # Should extract the Free Cash Flow column
        expected_fcf = [80_000, 88_000, 96_800, 106_480, 117_128]

        self.assertEqual(len(fcf_series), 5)
        for i, expected in enumerate(expected_fcf):
            self.assertAlmostEqual(fcf_series.iloc[i], expected, places=0)

    def test_complete_dcf_valuation(self):
        """Test complete DCF valuation calculation"""

        # Run complete DCF valuation
        dcf_results = self.dcf_engine.calculate_dcf_valuation(
            self.sample_projections, self.sample_dcf_assumptions
        )

        # Verify results structure
        self.assertIsInstance(dcf_results, DCFResults)
        self.assertGreater(dcf_results.share_price, 0)
        self.assertGreater(dcf_results.enterprise_value, 0)
        self.assertGreater(dcf_results.pv_forecast_fcf, 0)
        self.assertGreater(dcf_results.pv_terminal_value, 0)

        # Enterprise value should equal PV of FCF + PV of terminal value
        expected_ev = dcf_results.pv_forecast_fcf + dcf_results.pv_terminal_value
        self.assertAlmostEqual(
            dcf_results.enterprise_value, expected_ev, places=0)

        # Share price should be positive and reasonable
        self.assertGreater(dcf_results.share_price, 0)
        self.assertLess(dcf_results.share_price, 1000)  # Sanity check

    def test_dcf_with_adjustments(self):
        """Test DCF valuation with cash/debt adjustments"""

        # Create assumptions with adjustments
        adjusted_assumptions = DCFAssumptions(
            risk_free_rate=0.025,
            market_risk_premium=0.06,
            beta=1.2,
            cost_of_debt=0.04,
            tax_rate=0.21,
            target_debt_ratio=0.20,
            terminal_growth_rate=0.025,
            cash_adjustment=50_000,  # Add excess cash
            debt_adjustment=100_000,  # Subtract net debt
            shares_outstanding=1_000_000
        )

        dcf_results = self.dcf_engine.calculate_dcf_valuation(
            self.sample_projections, adjusted_assumptions
        )

        # Equity value should reflect adjustments
        expected_equity_value = dcf_results.enterprise_value + 50_000 - 100_000
        self.assertAlmostEqual(dcf_results.equity_value,
                               expected_equity_value, places=0)

    def test_sensitivity_analysis(self):
        """Test basic sensitivity analysis functionality"""

        # Test WACC sensitivity
        wacc_range = [0.08, 0.09, 0.10, 0.11, 0.12]
        sensitivity_results = self.dcf_engine.sensitivity_analysis(
            self.sample_projections, self.sample_dcf_assumptions,
            {'wacc': wacc_range}
        )

        # Should have results for each WACC value
        wacc_results = sensitivity_results[sensitivity_results['parameter'] == 'wacc']
        self.assertEqual(len(wacc_results), len(wacc_range))

        # Share prices should be inversely related to WACC
        prices = wacc_results.sort_values('value')['share_price'].values
        for i in range(1, len(prices)):
            # Higher WACC = lower price
            self.assertLess(prices[i], prices[i-1])

    def test_two_way_sensitivity(self):
        """Test two-way sensitivity analysis"""

        wacc_range = [0.08, 0.10, 0.12]
        terminal_growth_range = [0.015, 0.025, 0.035]

        two_way_results = self.dcf_engine.two_way_sensitivity(
            self.sample_projections, self.sample_dcf_assumptions,
            'wacc', wacc_range, 'terminal_growth_rate', terminal_growth_range
        )

        # Should have proper matrix dimensions
        self.assertEqual(two_way_results.price_matrix.shape,
                         (len(wacc_range), len(terminal_growth_range)))

        # All prices should be positive
        self.assertTrue(np.all(two_way_results.price_matrix > 0))

    def test_monte_carlo_simulation(self):
        """Test Monte Carlo simulation"""

        parameter_distributions = {
            'wacc': {'mean': 0.10, 'std': 0.01},
            'terminal_growth_rate': {'mean': 0.025, 'std': 0.005}
        }

        mc_results = self.dcf_engine.monte_carlo_simulation(
            self.sample_projections, self.sample_dcf_assumptions,
            parameter_distributions, num_simulations=100
        )

        # Should have 100 simulation results
        self.assertEqual(len(mc_results), 100)

        # All prices should be positive
        prices = mc_results['share_price'].values
        self.assertTrue(np.all(prices > 0))

        # Prices should have reasonable distribution
        self.assertLess(np.std(prices), np.mean(
            prices))  # CV should be reasonable

    def test_edge_cases(self):
        """Test edge cases and error handling"""

        # Test with zero terminal growth
        zero_growth_assumptions = DCFAssumptions(
            risk_free_rate=0.025,
            market_risk_premium=0.06,
            beta=1.2,
            cost_of_debt=0.04,
            tax_rate=0.21,
            target_debt_ratio=0.20,
            terminal_growth_rate=0.0,  # Zero growth
            shares_outstanding=1_000_000
        )

        dcf_results = self.dcf_engine.calculate_dcf_valuation(
            self.sample_projections, zero_growth_assumptions
        )

        self.assertGreater(dcf_results.share_price, 0)

        # Test with high WACC (should result in lower valuation)
        high_wacc_assumptions = DCFAssumptions(
            risk_free_rate=0.08,  # High risk-free rate
            market_risk_premium=0.10,  # High risk premium
            beta=2.0,  # High beta
            cost_of_debt=0.08,
            tax_rate=0.21,
            target_debt_ratio=0.20,
            terminal_growth_rate=0.025,
            shares_outstanding=1_000_000
        )

        high_wacc_results = self.dcf_engine.calculate_dcf_valuation(
            self.sample_projections, high_wacc_assumptions
        )

        # Should result in lower valuation than base case
        base_results = self.dcf_engine.calculate_dcf_valuation(
            self.sample_projections, self.sample_dcf_assumptions
        )

        self.assertLess(high_wacc_results.share_price,
                        base_results.share_price)

    def test_mathematical_relationships(self):
        """Test mathematical relationships in DCF model"""

        dcf_results = self.dcf_engine.calculate_dcf_valuation(
            self.sample_projections, self.sample_dcf_assumptions
        )

        # Test present value relationships
        total_pv_fcf = dcf_results.pv_fcf_by_year.sum()
        self.assertAlmostEqual(
            total_pv_fcf, dcf_results.pv_forecast_fcf, places=0)

        # Test discount factor relationships
        for i, (year, discount_factor) in enumerate(dcf_results.discount_factors.items()):
            expected_df = 1 / (1 + dcf_results.wacc) ** (i + 0.5)
            self.assertAlmostEqual(discount_factor, expected_df, places=4)

        # Test FCF to PV relationships
        for i, (year, fcf) in enumerate(dcf_results.forecast_fcf.items()):
            expected_pv = fcf * dcf_results.discount_factors.iloc[i]
            actual_pv = dcf_results.pv_fcf_by_year.iloc[i]
            self.assertAlmostEqual(actual_pv, expected_pv, places=0)

    def test_data_validation(self):
        """Test input data validation"""

        # Test with invalid assumptions
        invalid_assumptions = DCFAssumptions(
            risk_free_rate=-0.01,  # Negative risk-free rate
            market_risk_premium=0.06,
            beta=1.2,
            cost_of_debt=0.04,
            tax_rate=0.21,
            target_debt_ratio=0.20,
            # Terminal growth > WACC (would cause issues)
            terminal_growth_rate=0.15,
            shares_outstanding=1_000_000
        )

        # This should either handle gracefully or raise appropriate error
        try:
            dcf_results = self.dcf_engine.calculate_dcf_valuation(
                self.sample_projections, invalid_assumptions
            )
            # If it doesn't raise an error, results should still be reasonable
            self.assertGreater(dcf_results.share_price, 0)
        except (ValueError, ZeroDivisionError):
            # Expected for invalid inputs
            pass


class TestDCFMathematicalAccuracy(unittest.TestCase):
    """Test mathematical accuracy of DCF calculations"""

    def test_npv_calculation_accuracy(self):
        """Test NPV calculation matches manual calculation"""

        # Simple test case with known values
        cash_flows = np.array([100, 110, 121, 133.1, 146.41])
        discount_rate = 0.10

        # Manual NPV calculation
        expected_npv = 0
        for i, cf in enumerate(cash_flows):
            # Mid-year convention
            expected_npv += cf / (1 + discount_rate) ** (i + 0.5)

        # Create simple projections for testing
        dates = pd.date_range(start='2024-12-31', periods=5, freq='Y')
        fcf_series = pd.Series(cash_flows, index=[date.year for date in dates])

        # Calculate using DCF engine
        dcf_engine = DCFValuation()
        discount_factors = dcf_engine._calculate_discount_factors(
            fcf_series.index, discount_rate, [])
        calculated_npv = (fcf_series * discount_factors).sum()

        self.assertAlmostEqual(calculated_npv, expected_npv, places=2)

    def test_terminal_value_formula_accuracy(self):
        """Test terminal value formula implementation"""

        # Test parameters
        final_fcf = 100_000
        growth_rate = 0.03
        discount_rate = 0.10

        # Manual calculation
        terminal_fcf = final_fcf * (1 + growth_rate)
        expected_terminal_value = terminal_fcf / (discount_rate - growth_rate)

        # Test the calculation components
        dcf_engine = DCFValuation()

        # Create mock projections
        dates = pd.date_range(start='2024-12-31', periods=5, freq='Y')
        mock_cashflow = pd.DataFrame({
            'Free Cash Flow': [80000, 85000, 90000, 95000, final_fcf]
        }, index=dates)

        mock_projections = ProjectedStatements(
            income_statement=pd.DataFrame(index=dates),
            balance_sheet=pd.DataFrame(index=dates),
            cash_flow=mock_cashflow,
            assumptions=ProjectionAssumptions(),
            ticker='TEST',
            currency='USD',
            base_year=2023,
            projection_notes=[]
        )

        mock_assumptions = DCFAssumptions(terminal_growth_rate=growth_rate)

        terminal_value, pv_terminal_value = dcf_engine._calculate_terminal_value(
            mock_projections, mock_assumptions, discount_rate, 5, []
        )

        self.assertAlmostEqual(
            terminal_value, expected_terminal_value, places=0)

    def test_wacc_formula_accuracy(self):
        """Test WACC formula implementation"""

        # Test parameters
        risk_free = 0.025
        beta = 1.5
        market_premium = 0.06
        cost_of_debt = 0.05
        tax_rate = 0.25
        debt_ratio = 0.30

        # Manual WACC calculation
        cost_of_equity = risk_free + beta * market_premium
        after_tax_cost_debt = cost_of_debt * (1 - tax_rate)
        equity_weight = 1 - debt_ratio
        expected_wacc = equity_weight * cost_of_equity + debt_ratio * after_tax_cost_debt

        # Test using DCF engine
        dcf_engine = DCFValuation()
        assumptions = DCFAssumptions(
            risk_free_rate=risk_free,
            beta=beta,
            market_risk_premium=market_premium,
            cost_of_debt=cost_of_debt,
            tax_rate=tax_rate,
            target_debt_ratio=debt_ratio
        )

        calculated_wacc, calc_cost_equity, calc_after_tax_debt = dcf_engine._calculate_wacc(
            assumptions, [])

        self.assertAlmostEqual(calculated_wacc, expected_wacc, places=6)
        self.assertAlmostEqual(calc_cost_equity, cost_of_equity, places=6)
        self.assertAlmostEqual(calc_after_tax_debt,
                               after_tax_cost_debt, places=6)


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()

    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestDCFValuation))
    test_suite.addTest(unittest.makeSuite(TestDCFMathematicalAccuracy))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)

    # Print summary
    print(f"\n{'='*60}")
    print("DCF TESTING SUMMARY")
    print(f"{'='*60}")
    print(f"Tests Run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(
        f"Success Rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")

    if result.failures:
        print(f"\nFAILURES ({len(result.failures)}):")
        for test, traceback in result.failures:
            print(f"- {test}")

    if result.errors:
        print(f"\nERRORS ({len(result.errors)}):")
        for test, traceback in result.errors:
            print(f"- {test}")

    print(f"{'='*60}")
