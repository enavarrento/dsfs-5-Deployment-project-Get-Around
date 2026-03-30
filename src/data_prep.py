import pandas as pd
import numpy as np

def load_and_prepare_data(filepath: str) -> pd.DataFrame:
    """
    Loads the delay analysis dataset and performs cross-analysis 
    to link previous rentals with current rentals.
    """
    df = pd.read_excel(filepath)
    
    # Isolate rentals that have a previous rental
    df_with_prev = df[df['previous_ended_rental_id'].notnull()].copy()
    
    # Merge to get the details of the previous rental
    # Left: Current rental, Right: Previous rental
    merged_df = pd.merge(
        df_with_prev,
        df,
        left_on='previous_ended_rental_id',
        right_on='rental_id',
        suffixes=('_current', '_previous')
    )
    
    # Cross-analysis calculations
    # 1. Did the previous driver checkout late?
    merged_df['previous_was_late'] = merged_df['delay_at_checkout_in_minutes_previous'] > 0
    
    # 2. Did the late checkout eat into the current rental's time gap?
    merged_df['current_is_impacted'] = (
        merged_df['delay_at_checkout_in_minutes_previous'] > 
        merged_df['time_delta_with_previous_rental_in_minutes_current']
    )
    
    return merged_df

def calculate_threshold_impact(df: pd.DataFrame, threshold: int, scope: str) -> dict:
    """
    Calculates the impact of a specific minimum delay threshold.
    Returns metrics on problematic cases solved vs. lost rentals.
    """
    # Filter by scope if needed
    if scope != "all":
        df = df[df['checkin_type_current'] == scope]
        
    # Rentals that fall under the threshold (would be prevented by the new feature)
    prevented_rentals = df[df['time_delta_with_previous_rental_in_minutes_current'] < threshold]
    
    # Solved cases: Rentals that were actually impacted and are now prevented
    cases_solved = prevented_rentals[prevented_rentals['current_is_impacted'] == True]
    
    # Unnecessary loss: Rentals that were NOT impacted but are still prevented
    lost_revenue_cases = prevented_rentals[prevented_rentals['current_is_impacted'] == False]
    
    metrics = {
        "total_consecutive_rentals": len(df),
        "total_impacted_cases": len(df[df['current_is_impacted'] == True]),
        "prevented_rentals_count": len(prevented_rentals),
        "problematic_cases_solved": len(cases_solved),
        "lost_revenue_cases": len(lost_revenue_cases)
    }
    
    return metrics