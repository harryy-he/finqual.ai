from __future__ import annotations
import pandas as pd
from abc import ABC, abstractmethod


class PanelEngine(ABC):
    """
    Engine for multi-series panel operations.
    
    Responsible for:
    - get_panel()              # aligned daily panel
    - get_correlations()       # cross-series correlations
    - get_panel_stats()        # panel-level descriptives
    """
    
    @abstractmethod
    def get_panel(
        self,
        series_ids: list[str],
        start_date: str,
        labels: dict | None = None,
    ) -> pd.DataFrame:
        """
        Create an aligned daily panel from multiple series.
        
        Parameters:
            series_ids: List of series identifiers
            start_date: Start date for the panel
            labels: Optional label overrides
            
        Returns:
            DataFrame with aligned daily values across series
        """
        pass
    
    @abstractmethod
    def get_correlations(
        self,
        panel: pd.DataFrame,
        method: str = "pearson",
    ) -> pd.DataFrame:
        """
        Calculate cross-series correlations.
        
        Parameters:
            panel: DataFrame with panel data
            method: Correlation method ('pearson', 'spearman', 'kendall')
            
        Returns:
            Correlation matrix
        """
        pass
    
    @abstractmethod
    def get_panel_stats(
        self,
        panel: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate panel-level descriptive statistics.
        
        Parameters:
            panel: DataFrame with panel data
            
        Returns:
            DataFrame with panel statistics
        """
        pass
