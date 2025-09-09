"""
Visualization Module

Creates professional charts and graphs for financial analysis.
Includes historical trends, projections, DCF analysis, and sensitivity visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo

from .statement_linker import LinkedStatements
from .projections import ProjectedStatements
from .dcf import DCFResults
from .sensitivity import SensitivityResults, TwoWaySensitivityResults, MonteCarloResults

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style preferences
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class Visualizer:
    """
    Creates professional visualizations for financial analysis.
    Supports both static (matplotlib/seaborn) and interactive (plotly) charts.
    """

    def __init__(self, style: str = 'professional'):
        """
        Initialize visualizer with styling preferences

        Args:
            style: Style theme ('professional', 'modern', 'classic')
        """
        self.style = style
        self.colors = self._get_color_scheme()

        # Configure matplotlib settings
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['legend.fontsize'] = 10

    def _get_color_scheme(self) -> Dict[str, str]:
        """Get color scheme based on style"""

        if self.style == 'professional':
            return {
                'primary': '#2E86AB',
                'secondary': '#A23B72',
                'accent': '#F18F01',
                'success': '#C73E1D',
                'neutral': '#6C757D',
                'light': '#F8F9FA',
                'dark': '#212529'
            }
        elif self.style == 'modern':
            return {
                'primary': '#6366F1',
                'secondary': '#EC4899',
                'accent': '#F59E0B',
                'success': '#10B981',
                'neutral': '#6B7280',
                'light': '#F9FAFB',
                'dark': '#111827'
            }
        else:  # classic
            return {
                'primary': '#1f77b4',
                'secondary': '#ff7f0e',
                'accent': '#2ca02c',
                'success': '#d62728',
                'neutral': '#7f7f7f',
                'light': '#f0f0f0',
                'dark': '#2f2f2f'
            }

    def create_historical_analysis_chart(self, historical_data: LinkedStatements,
                                         output_path: str = "charts/historical_analysis.html") -> None:
        """Create comprehensive historical analysis dashboard"""

        logger.info("Creating historical analysis chart")

        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Revenue & Growth', 'Profitability Metrics',
                            'Cash Flow Analysis', 'Balance Sheet Trends'),
            specs=[[{"secondary_y": True}, {"secondary_y": True}],
                   [{"secondary_y": True}, {"secondary_y": True}]]
        )

        # Extract data
        years = [date.year for date in historical_data.income_statement.index]
        revenue = historical_data.income_statement['Total Revenue'].values
        net_income = historical_data.income_statement['Net Income'].values
        operating_income = historical_data.income_statement.get(
            'Operating Income', net_income).values

        # Revenue and growth
        revenue_growth = [
            0] + [(revenue[i] / revenue[i-1] - 1) * 100 for i in range(1, len(revenue))]

        fig.add_trace(
            go.Bar(x=years, y=revenue / 1e6, name='Revenue ($M)',
                   marker_color=self.colors['primary']),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=years, y=revenue_growth, mode='lines+markers',
                       name='Revenue Growth (%)', line=dict(color=self.colors['accent'])),
            row=1, col=1, secondary_y=True
        )

        # Profitability metrics
        gross_profit = historical_data.income_statement.get(
            'Gross Profit', revenue * 0.3).values
        gross_margin = (gross_profit / revenue) * 100
        operating_margin = (operating_income / revenue) * 100
        net_margin = (net_income / revenue) * 100

        fig.add_trace(
            go.Scatter(x=years, y=gross_margin, mode='lines+markers',
                       name='Gross Margin (%)', line=dict(color=self.colors['primary'])),
            row=1, col=2
        )

        fig.add_trace(
            go.Scatter(x=years, y=operating_margin, mode='lines+markers',
                       name='Operating Margin (%)', line=dict(color=self.colors['secondary'])),
            row=1, col=2
        )

        fig.add_trace(
            go.Scatter(x=years, y=net_margin, mode='lines+markers',
                       name='Net Margin (%)', line=dict(color=self.colors['accent'])),
            row=1, col=2
        )

        # Cash flow analysis
        if 'Operating Cash Flow' in historical_data.cash_flow.columns:
            ocf = historical_data.cash_flow['Operating Cash Flow'].values
            fcf = historical_data.cash_flow.get(
                'Free Cash Flow', ocf * 0.8).values

            fig.add_trace(
                go.Bar(x=years, y=ocf / 1e6, name='Operating Cash Flow ($M)',
                       marker_color=self.colors['primary'], opacity=0.7),
                row=2, col=1
            )

            fig.add_trace(
                go.Bar(x=years, y=fcf / 1e6, name='Free Cash Flow ($M)',
                       marker_color=self.colors['secondary'], opacity=0.7),
                row=2, col=1
            )

        # Balance sheet trends
        total_assets = historical_data.balance_sheet['Total Assets'].values
        total_debt = historical_data.balance_sheet.get(
            'Long Term Debt', total_assets * 0.2).values
        equity = historical_data.balance_sheet['Total Shareholders Equity'].values

        fig.add_trace(
            go.Scatter(x=years, y=total_assets / 1e6, mode='lines+markers',
                       name='Total Assets ($M)', line=dict(color=self.colors['primary'])),
            row=2, col=2
        )

        fig.add_trace(
            go.Scatter(x=years, y=total_debt / 1e6, mode='lines+markers',
                       name='Total Debt ($M)', line=dict(color=self.colors['secondary'])),
            row=2, col=2
        )

        fig.add_trace(
            go.Scatter(x=years, y=equity / 1e6, mode='lines+markers',
                       name='Shareholders Equity ($M)', line=dict(color=self.colors['accent'])),
            row=2, col=2
        )

        # Update layout
        fig.update_layout(
            title=f'Historical Financial Analysis - {historical_data.ticker}',
            showlegend=True,
            height=800,
            template='plotly_white'
        )

        # Update y-axes
        fig.update_yaxes(title_text="Revenue ($M)", row=1, col=1)
        fig.update_yaxes(title_text="Growth (%)",
                         row=1, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Margin (%)", row=1, col=2)
        fig.update_yaxes(title_text="Cash Flow ($M)", row=2, col=1)
        fig.update_yaxes(title_text="Amount ($M)", row=2, col=2)

        # Save chart
        fig.write_html(output_path)
        logger.info(f"Historical analysis chart saved to {output_path}")

    def create_projection_comparison_chart(self, historical_data: LinkedStatements,
                                           projections: ProjectedStatements,
                                           output_path: str = "charts/projection_comparison.html") -> None:
        """Create chart comparing historical vs projected data"""

        logger.info("Creating projection comparison chart")

        # Prepare data
        hist_years = [
            date.year for date in historical_data.income_statement.index]
        proj_years = [date.year for date in projections.income_statement.index]
        all_years = hist_years + proj_years

        # Revenue data
        hist_revenue = historical_data.income_statement['Total Revenue'].values
        proj_revenue = projections.income_statement['Total Revenue'].values

        # Net income data
        hist_net_income = historical_data.income_statement['Net Income'].values
        proj_net_income = projections.income_statement['Net Income'].values

        # Free cash flow data
        hist_fcf = historical_data.cash_flow.get(
            'Free Cash Flow', hist_net_income * 0.8).values
        proj_fcf = projections.cash_flow['Free Cash Flow'].values

        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Revenue Projection', 'Net Income Projection',
                            'Free Cash Flow Projection', 'Key Metrics Growth'),
            specs=[[{}, {}], [{}, {}]]
        )

        # Revenue chart
        fig.add_trace(
            go.Scatter(x=hist_years, y=hist_revenue / 1e6, mode='lines+markers',
                       name='Historical Revenue', line=dict(color=self.colors['primary'], width=3)),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=proj_years, y=proj_revenue / 1e6, mode='lines+markers',
                       name='Projected Revenue', line=dict(color=self.colors['secondary'], width=3, dash='dash')),
            row=1, col=1
        )

        # Net Income chart
        fig.add_trace(
            go.Scatter(x=hist_years, y=hist_net_income / 1e6, mode='lines+markers',
                       name='Historical Net Income', line=dict(color=self.colors['primary'], width=3)),
            row=1, col=2
        )

        fig.add_trace(
            go.Scatter(x=proj_years, y=proj_net_income / 1e6, mode='lines+markers',
                       name='Projected Net Income', line=dict(color=self.colors['secondary'], width=3, dash='dash')),
            row=1, col=2
        )

        # Free Cash Flow chart
        fig.add_trace(
            go.Scatter(x=hist_years, y=hist_fcf / 1e6, mode='lines+markers',
                       name='Historical FCF', line=dict(color=self.colors['primary'], width=3)),
            row=2, col=1
        )

        fig.add_trace(
            go.Scatter(x=proj_years, y=proj_fcf / 1e6, mode='lines+markers',
                       name='Projected FCF', line=dict(color=self.colors['secondary'], width=3, dash='dash')),
            row=2, col=1
        )

        # Growth rates comparison
        all_revenue = list(hist_revenue) + list(proj_revenue)
        revenue_growth = [0] + [(all_revenue[i] / all_revenue[i-1] - 1)
                                * 100 for i in range(1, len(all_revenue))]

        # Split growth rates
        hist_growth = revenue_growth[:len(hist_years)]
        # Include last historical for continuity
        proj_growth = revenue_growth[len(hist_years)-1:]

        fig.add_trace(
            go.Bar(x=hist_years, y=hist_growth, name='Historical Growth (%)',
                   marker_color=self.colors['primary'], opacity=0.7),
            row=2, col=2
        )

        fig.add_trace(
            go.Bar(x=proj_years, y=proj_growth[1:], name='Projected Growth (%)',
                   marker_color=self.colors['secondary'], opacity=0.7),
            row=2, col=2
        )

        # Update layout
        fig.update_layout(
            title=f'Historical vs Projected Financial Performance - {projections.ticker}',
            showlegend=True,
            height=800,
            template='plotly_white'
        )

        # Update y-axes
        fig.update_yaxes(title_text="Revenue ($M)", row=1, col=1)
        fig.update_yaxes(title_text="Net Income ($M)", row=1, col=2)
        fig.update_yaxes(title_text="Free Cash Flow ($M)", row=2, col=1)
        fig.update_yaxes(title_text="Growth Rate (%)", row=2, col=2)

        # Save chart
        fig.write_html(output_path)
        logger.info(f"Projection comparison chart saved to {output_path}")

    def create_dcf_waterfall_chart(self, dcf_results: DCFResults,
                                   output_path: str = "charts/dcf_waterfall.html") -> None:
        """Create DCF valuation waterfall chart"""

        logger.info("Creating DCF waterfall chart")

        # Prepare waterfall data
        categories = ['PV of FCF'] + [str(year) for year in dcf_results.forecast_fcf.index] + [
            'Terminal Value', 'Enterprise Value']

        # Values for waterfall
        values = [0]  # Start at 0
        values.extend(dcf_results.pv_fcf_by_year.values)
        values.append(dcf_results.pv_terminal_value)
        values.append(0)  # End point (will be calculated)

        # Create waterfall chart
        fig = go.Figure(go.Waterfall(
            name="DCF Valuation",
            orientation="v",
            measure=["absolute"] + ["relative"] *
            (len(values) - 2) + ["total"],
            x=categories,
            textposition="outside",
            text=[f"${v/1e6:.1f}M" if v != 0 else "" for v in values],
            y=values,
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            increasing={"marker": {"color": self.colors['primary']}},
            decreasing={"marker": {"color": self.colors['secondary']}},
            totals={"marker": {"color": self.colors['accent']}}
        ))

        fig.update_layout(
            title=f"DCF Valuation Waterfall - {dcf_results.ticker}",
            xaxis_title="Components",
            yaxis_title="Value ($)",
            template='plotly_white',
            height=600
        )

        # Save chart
        fig.write_html(output_path)
        logger.info(f"DCF waterfall chart saved to {output_path}")

    def create_sensitivity_heatmap(self, sensitivity_results: TwoWaySensitivityResults,
                                   output_path: str = "charts/sensitivity_heatmap.html") -> None:
        """Create sensitivity analysis heatmap"""

        logger.info("Creating sensitivity heatmap")

        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=sensitivity_results.price_matrix,
            x=[f"{v:.1%}" if 'rate' in sensitivity_results.param2_name.lower() else f"{v:.2f}"
               for v in sensitivity_results.param2_values],
            y=[f"{v:.1%}" if 'rate' in sensitivity_results.param1_name.lower() else f"{v:.2f}"
               for v in sensitivity_results.param1_values],
            colorscale='RdYlGn',
            zmid=sensitivity_results.base_case_price,
            text=np.round(sensitivity_results.price_matrix, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))

        fig.update_layout(
            title=f'Sensitivity Analysis: {sensitivity_results.param1_name} vs {sensitivity_results.param2_name}',
            xaxis_title=sensitivity_results.param2_name,
            yaxis_title=sensitivity_results.param1_name,
            template='plotly_white',
            height=600,
            width=800
        )

        # Save chart
        fig.write_html(output_path)
        logger.info(f"Sensitivity heatmap saved to {output_path}")

    def create_monte_carlo_distribution(self, mc_results: MonteCarloResults,
                                        output_path: str = "charts/monte_carlo_distribution.html") -> None:
        """Create Monte Carlo simulation results distribution"""

        logger.info("Creating Monte Carlo distribution chart")

        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Price Distribution', 'Cumulative Distribution',
                            'Key Statistics', 'Parameter Correlations'),
            specs=[[{}, {}], [{"type": "table"}, {}]]
        )

        # Histogram of prices
        fig.add_trace(
            go.Histogram(x=mc_results.simulation_prices, nbinsx=50, name='Price Distribution',
                         marker_color=self.colors['primary'], opacity=0.7),
            row=1, col=1
        )

        # Add base case line
        fig.add_vline(x=mc_results.base_case_price, line_dash="dash", line_color=self.colors['accent'],
                      annotation_text=f"Base Case: ${mc_results.base_case_price:.2f}", row=1, col=1)

        # Cumulative distribution
        sorted_prices = np.sort(mc_results.simulation_prices)
        cumulative_prob = np.arange(
            1, len(sorted_prices) + 1) / len(sorted_prices)

        fig.add_trace(
            go.Scatter(x=sorted_prices, y=cumulative_prob, mode='lines',
                       name='Cumulative Distribution', line=dict(color=self.colors['secondary'], width=2)),
            row=1, col=2
        )

        # Add percentile lines
        for percentile in [5, 25, 75, 95]:
            price_at_percentile = np.percentile(
                mc_results.simulation_prices, percentile)
            fig.add_hline(y=percentile/100, line_dash="dot", line_color=self.colors['neutral'],
                          annotation_text=f"{percentile}th percentile", row=1, col=2)

        # Statistics table
        stats_data = [
            ['Statistic', 'Value'],
            ['Mean Price', f'${mc_results.mean_price:.2f}'],
            ['Median Price', f'${mc_results.median_price:.2f}'],
            ['Standard Deviation', f'${mc_results.std_price:.2f}'],
            ['5th Percentile', f'${mc_results.percentiles[5]:.2f}'],
            ['95th Percentile', f'${mc_results.percentiles[95]:.2f}'],
            ['Probability > Base', f'{mc_results.probability_above_base:.1%}'],
            ['Value at Risk (95%)', f'${mc_results.var_95:.2f}']
        ]

        fig.add_trace(
            go.Table(
                header=dict(values=stats_data[0],
                            fill_color=self.colors['light']),
                cells=dict(values=list(
                    zip(*stats_data[1:])), fill_color='white')
            ),
            row=2, col=1
        )

        # Parameter correlation (if available)
        if not mc_results.scenario_parameters.empty:
            numeric_params = mc_results.scenario_parameters.select_dtypes(include=[
                                                                          np.number])
            if len(numeric_params.columns) > 1:
                corr_matrix = numeric_params.corr()

                fig.add_trace(
                    go.Heatmap(
                        z=corr_matrix.values,
                        x=corr_matrix.columns,
                        y=corr_matrix.columns,
                        colorscale='RdBu',
                        zmid=0,
                        text=np.round(corr_matrix.values, 2),
                        texttemplate="%{text}",
                        textfont={"size": 8}
                    ),
                    row=2, col=2
                )

        fig.update_layout(
            title='Monte Carlo Simulation Results',
            showlegend=True,
            height=800,
            template='plotly_white'
        )

        # Update axes
        fig.update_xaxes(title_text="Share Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Frequency", row=1, col=1)
        fig.update_xaxes(title_text="Share Price ($)", row=1, col=2)
        fig.update_yaxes(title_text="Cumulative Probability", row=1, col=2)

        # Save chart
        fig.write_html(output_path)
        logger.info(f"Monte Carlo distribution chart saved to {output_path}")

    def create_scenario_comparison_chart(self, scenario_results: pd.DataFrame,
                                         output_path: str = "charts/scenario_comparison.html") -> None:
        """Create scenario analysis comparison chart"""

        logger.info("Creating scenario comparison chart")

        # Sort scenarios by share price
        scenario_results = scenario_results.sort_values('share_price')

        # Create horizontal bar chart
        fig = go.Figure()

        # Color bars based on performance vs base case
        colors = []
        for _, row in scenario_results.iterrows():
            if row['scenario'] == 'Base Case':
                colors.append(self.colors['neutral'])
            elif row['price_vs_base_pct'] > 0:
                colors.append(self.colors['primary'])
            else:
                colors.append(self.colors['secondary'])

        fig.add_trace(
            go.Bar(
                y=scenario_results['scenario'],
                x=scenario_results['share_price'],
                orientation='h',
                marker_color=colors,
                text=[f"${price:.2f}" for price in scenario_results['share_price']],
                textposition='auto'
            )
        )

        # Add base case reference line
        base_case_price = scenario_results[scenario_results['scenario']
                                           == 'Base Case']['share_price'].iloc[0]
        fig.add_vline(x=base_case_price, line_dash="dash", line_color=self.colors['accent'],
                      annotation_text=f"Base Case: ${base_case_price:.2f}")

        fig.update_layout(
            title='Scenario Analysis - Share Price Comparison',
            xaxis_title='Share Price ($)',
            yaxis_title='Scenarios',
            template='plotly_white',
            height=400 + len(scenario_results) * 30
        )

        # Save chart
        fig.write_html(output_path)
        logger.info(f"Scenario comparison chart saved to {output_path}")

    def create_comprehensive_dashboard(self, historical_data: LinkedStatements,
                                       projections: ProjectedStatements,
                                       dcf_results: DCFResults,
                                       output_path: str = "charts/comprehensive_dashboard.html") -> None:
        """Create comprehensive financial analysis dashboard"""

        logger.info("Creating comprehensive dashboard")

        # Create large subplot grid
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                'Revenue Trends', 'Profitability Analysis', 'Cash Flow Performance',
                'Balance Sheet Strength', 'DCF Valuation Components', 'Key Ratios',
                'Growth Projections', 'Margin Analysis', 'Return Metrics'
            ),
            specs=[
                [{"secondary_y": True}, {"secondary_y": True}, {"secondary_y": True}],
                [{}, {"type": "pie"}, {}],
                [{"secondary_y": True}, {"secondary_y": True}, {}]
            ]
        )

        # Prepare combined data
        hist_years = [
            date.year for date in historical_data.income_statement.index]
        proj_years = [date.year for date in projections.income_statement.index]
        all_years = hist_years + proj_years

        hist_revenue = historical_data.income_statement['Total Revenue'].values
        proj_revenue = projections.income_statement['Total Revenue'].values
        all_revenue = list(hist_revenue) + list(proj_revenue)

        # 1. Revenue Trends
        fig.add_trace(
            go.Scatter(x=hist_years, y=hist_revenue / 1e6, mode='lines+markers',
                       name='Historical Revenue', line=dict(color=self.colors['primary'], width=3)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=proj_years, y=proj_revenue / 1e6, mode='lines+markers',
                       name='Projected Revenue', line=dict(color=self.colors['secondary'], width=3, dash='dash')),
            row=1, col=1
        )

        # Revenue growth on secondary y-axis
        revenue_growth = [0] + [(all_revenue[i] / all_revenue[i-1] - 1)
                                * 100 for i in range(1, len(all_revenue))]
        fig.add_trace(
            go.Scatter(x=all_years, y=revenue_growth, mode='markers', name='Revenue Growth %',
                       marker=dict(color=self.colors['accent'], size=8)),
            row=1, col=1, secondary_y=True
        )

        # 2. Profitability Analysis
        hist_net_income = historical_data.income_statement['Net Income'].values
        proj_net_income = projections.income_statement['Net Income'].values

        fig.add_trace(
            go.Scatter(x=hist_years, y=(hist_net_income / hist_revenue) * 100, mode='lines+markers',
                       name='Historical Net Margin %', line=dict(color=self.colors['primary'])),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=proj_years, y=(proj_net_income / proj_revenue) * 100, mode='lines+markers',
                       name='Projected Net Margin %', line=dict(color=self.colors['secondary'], dash='dash')),
            row=1, col=2
        )

        # 3. Cash Flow Performance
        hist_fcf = historical_data.cash_flow.get(
            'Free Cash Flow', hist_net_income * 0.8).values
        proj_fcf = projections.cash_flow['Free Cash Flow'].values

        fig.add_trace(
            go.Bar(x=hist_years, y=hist_fcf / 1e6, name='Historical FCF ($M)',
                   marker_color=self.colors['primary'], opacity=0.7),
            row=1, col=3
        )
        fig.add_trace(
            go.Bar(x=proj_years, y=proj_fcf / 1e6, name='Projected FCF ($M)',
                   marker_color=self.colors['secondary'], opacity=0.7),
            row=1, col=3
        )

        # 4. Balance Sheet Strength
        total_assets = historical_data.balance_sheet['Total Assets'].iloc[-1]
        total_debt = historical_data.balance_sheet.get(
            'Long Term Debt', total_assets * 0.2).iloc[-1]
        equity = historical_data.balance_sheet['Total Shareholders Equity'].iloc[-1]

        fig.add_trace(
            go.Bar(x=['Assets', 'Debt', 'Equity'], y=[total_assets/1e6, total_debt/1e6, equity/1e6],
                   marker_color=[self.colors['primary'], self.colors['secondary'], self.colors['accent']]),
            row=2, col=1
        )

        # 5. DCF Valuation Components (Pie Chart)
        dcf_components = ['PV of FCF', 'Terminal Value']
        dcf_values = [dcf_results.pv_forecast_fcf,
                      dcf_results.pv_terminal_value]

        fig.add_trace(
            go.Pie(labels=dcf_components, values=dcf_values, hole=0.4,
                   marker_colors=[self.colors['primary'], self.colors['secondary']]),
            row=2, col=2
        )

        # 6. Key Ratios
        latest_revenue = hist_revenue[-1]
        latest_assets = total_assets
        asset_turnover = latest_revenue / latest_assets

        ratios = ['Asset Turnover', 'Debt/Equity', 'FCF Margin %']
        ratio_values = [
            asset_turnover, (total_debt / equity), (hist_fcf[-1] / latest_revenue) * 100]

        fig.add_trace(
            go.Bar(x=ratios, y=ratio_values,
                   marker_color=self.colors['accent']),
            row=2, col=3
        )

        # 7. Growth Projections
        proj_growth_rates = [(proj_revenue[i] / proj_revenue[i-1] - 1)
                             * 100 for i in range(1, len(proj_revenue))]

        fig.add_trace(
            go.Scatter(x=proj_years[1:], y=proj_growth_rates, mode='lines+markers',
                       name='Projected Growth %', line=dict(color=self.colors['primary'], width=3)),
            row=3, col=1
        )

        # 8. Margin Analysis
        proj_operating_income = projections.income_statement.get(
            'Operating Income', proj_net_income * 1.2).values
        proj_operating_margin = (proj_operating_income / proj_revenue) * 100
        proj_net_margin = (proj_net_income / proj_revenue) * 100

        fig.add_trace(
            go.Scatter(x=proj_years, y=proj_operating_margin, mode='lines+markers',
                       name='Operating Margin %', line=dict(color=self.colors['primary'])),
            row=3, col=2
        )
        fig.add_trace(
            go.Scatter(x=proj_years, y=proj_net_margin, mode='lines+markers',
                       name='Net Margin %', line=dict(color=self.colors['secondary'])),
            row=3, col=2
        )

        # 9. Return Metrics
        roe = (hist_net_income / equity) * 100
        roa = (hist_net_income / total_assets) * 100

        fig.add_trace(
            go.Bar(x=['ROE %', 'ROA %', 'WACC %'],
                   y=[roe[-1], roa[-1], dcf_results.wacc * 100],
                   marker_color=[self.colors['primary'], self.colors['secondary'], self.colors['accent']]),
            row=3, col=3
        )

        # Update layout
        fig.update_layout(
            title=f'Comprehensive Financial Analysis Dashboard - {dcf_results.ticker}',
            showlegend=True,
            height=1200,
            template='plotly_white'
        )

        # Update axes labels
        fig.update_yaxes(title_text="Revenue ($M)", row=1, col=1)
        fig.update_yaxes(title_text="Growth %", row=1, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Margin %", row=1, col=2)
        fig.update_yaxes(title_text="FCF ($M)", row=1, col=3)
        fig.update_yaxes(title_text="Amount ($M)", row=2, col=1)
        fig.update_yaxes(title_text="Ratio", row=2, col=3)
        fig.update_yaxes(title_text="Growth %", row=3, col=1)
        fig.update_yaxes(title_text="Margin %", row=3, col=2)
        fig.update_yaxes(title_text="Return %", row=3, col=3)

        # Save dashboard
        fig.write_html(output_path)
        logger.info(f"Comprehensive dashboard saved to {output_path}")

    def export_all_charts(self, historical_data: LinkedStatements,
                          projections: ProjectedStatements,
                          dcf_results: DCFResults,
                          sensitivity_results: Optional[Dict] = None,
                          output_dir: str = "charts") -> None:
        """Export all visualization charts"""

        import os
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"Exporting all charts to {output_dir}")

        # Create all charts
        self.create_historical_analysis_chart(
            historical_data, f"{output_dir}/historical_analysis.html")
        self.create_projection_comparison_chart(
            historical_data, projections, f"{output_dir}/projection_comparison.html")
        self.create_dcf_waterfall_chart(
            dcf_results, f"{output_dir}/dcf_waterfall.html")
        self.create_comprehensive_dashboard(
            historical_data, projections, dcf_results, f"{output_dir}/comprehensive_dashboard.html")

        # Create sensitivity charts if results provided
        if sensitivity_results:
            if 'two_way' in sensitivity_results:
                for name, results in sensitivity_results['two_way'].items():
                    self.create_sensitivity_heatmap(
                        results, f"{output_dir}/sensitivity_{name.lower().replace(' ', '_')}.html")

            if 'monte_carlo' in sensitivity_results:
                self.create_monte_carlo_distribution(
                    sensitivity_results['monte_carlo'], f"{output_dir}/monte_carlo_distribution.html")

            if 'scenarios' in sensitivity_results:
                self.create_scenario_comparison_chart(
                    sensitivity_results['scenarios'], f"{output_dir}/scenario_comparison.html")

        logger.info("All charts exported successfully")


# Example usage and testing
def main():
    """Example usage of Visualizer"""

    from .data_fetch import DataFetcher
    from .data_clean import DataCleaner
    from .statement_linker import StatementLinker
    from .projections import ProjectionEngine, ProjectionAssumptions
    from .dcf import DCFValuation, DCFAssumptions

    # Create sample data pipeline
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("META", years=3)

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

    # Create visualizations
    visualizer = Visualizer(style='professional')

    print("Creating visualizations...")
    visualizer.create_historical_analysis_chart(historical_data)
    visualizer.create_projection_comparison_chart(historical_data, projections)
    visualizer.create_dcf_waterfall_chart(dcf_results)
    visualizer.create_comprehensive_dashboard(
        historical_data, projections, dcf_results)

    print("All visualizations created successfully!")


if __name__ == "__main__":
    main()
