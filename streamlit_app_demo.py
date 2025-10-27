import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Railway Booking Predictor - DEMO",
    page_icon="🚂",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def compute_demo_predictions(input_dict):
    """Generate demo predictions based on simple heuristics"""
    # Confirmation probability logic
    conf_score = 0.5
    
    # Higher for general quota
    if input_dict['Quota'] == 'GENERAL':
        conf_score += 0.2
    elif 'TATKAL' in input_dict['Quota']:
        conf_score -= 0.1
    
    # Higher for more lead time
    if input_dict['lead_time_days'] > 20:
        conf_score += 0.15
    elif input_dict['lead_time_days'] < 5:
        conf_score -= 0.2
    
    # Higher seat availability
    if input_dict.get('seat_availability', 0) > 50:
        conf_score += 0.15
    elif input_dict.get('seat_availability', 0) < 20:
        conf_score -= 0.2
    
    conf_prob = np.clip(conf_score, 0.1, 0.95)
    
    # Cancellation = inverse of confirmation with some randomness
    canc_prob = np.clip(1 - conf_prob + np.random.uniform(-0.1, 0.1), 0.05, 0.9)
    
    # Fare calculation
    class_mult = {'1AC': 3.5, '2AC': 2.8, '3AC': 2.0, 'SL': 1.0, 'CC': 1.8, 'EC': 2.2}
    base_fare = input_dict['travel_distance'] * 0.5 * class_mult.get(input_dict['Class of Travel'], 1)
    
    # Add surge for tatkal
    if 'TATKAL' in input_dict['Quota']:
        base_fare *= 1.3
    if 'PREMIUM' in input_dict['Quota']:
        base_fare *= 1.5
    
    # Low availability = higher fare
    if input_dict.get('seat_availability', 50) < 30:
        base_fare *= 1.2
    
    fare = round(np.clip(base_fare, 50, 10000), 2)
    
    return {
        'confirmation_probability': conf_prob,
        'cancellation_probability': canc_prob,
        'predicted_future_fare': fare
    }

def create_gauge_chart(value, title):
    """Create a gauge chart for probability visualization"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        number={'suffix': "%", 'font': {'size': 36}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 33], 'color': '#ffe6e6'},
                {'range': [33, 66], 'color': '#fff9e6'},
                {'range': [66, 100], 'color': '#e6ffe6'}
            ],
        }
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="white",
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

@st.cache_data
def load_data():
    """Load and cache the railway booking data"""
    try:
        df = pd.read_csv('Railway Ticket Confirmation.csv.csv')
        df.columns = [c.strip() for c in df.columns]
        
        # Parse dates
        if 'Booking Date' in df.columns:
            df['Booking Date'] = pd.to_datetime(df['Booking Date'], errors='coerce')
        if 'Date of Journey' in df.columns:
            df['Date of Journey'] = pd.to_datetime(df['Date of Journey'], errors='coerce')
        
        # Calculate lead time
        if 'Booking Date' in df.columns and 'Date of Journey' in df.columns:
            df['Lead Time (Days)'] = (df['Date of Journey'] - df['Booking Date']).dt.days
        
        return df, None
    except Exception as e:
        return None, str(e)

def show_data_visualizations(df):
    """Display comprehensive data visualizations"""
    st.markdown("---")
    st.markdown("# 📊 Data Insights & Visualizations")
    st.markdown(f"**Total Bookings in Dataset:** {len(df):,}")
    
    # Create tabs for different visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Overview", 
        "🚂 Train Analysis", 
        "🎫 Booking Patterns", 
        "📍 Route Analysis",
        "📅 Time Trends"
    ])
    
    with tab1:
        st.markdown("### 📈 Dataset Overview")
        
        # Enhanced metrics with trends
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Bookings", f"{len(df):,}", help="Total number of booking records in dataset")
        
        with col2:
            if 'Number of Passengers' in df.columns:
                total_passengers = df['Number of Passengers'].sum()
                avg_passengers = df['Number of Passengers'].mean()
                st.metric("Total Passengers", f"{int(total_passengers):,}", 
                         delta=f"Avg: {avg_passengers:.1f} per booking")
        
        with col3:
            if 'Class of Travel' in df.columns:
                unique_classes = df['Class of Travel'].nunique()
                most_popular = df['Class of Travel'].mode()[0] if len(df) > 0 else 'N/A'
                st.metric("Travel Classes", unique_classes, delta=f"Most popular: {most_popular}")
        
        with col4:
            if 'Train Type' in df.columns:
                unique_trains = df['Train Type'].nunique()
                st.metric("Train Types", unique_trains)
        
        # Enhanced Class distribution with percentages
        if 'Class of Travel' in df.columns:
            st.markdown("#### 🎫 Travel Class Distribution & Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                class_counts = df['Class of Travel'].value_counts()
                class_pct = (class_counts / len(df) * 100).round(1)
                
                # Create combined labels with counts and percentages
                labels = [f"{name}<br>{count:,} bookings ({pct}%)" 
                         for name, count, pct in zip(class_counts.index, class_counts.values, class_pct.values)]
                
                fig = go.Figure(data=[go.Pie(
                    labels=class_counts.index,
                    values=class_counts.values,
                    hole=0.4,
                    marker=dict(colors=px.colors.qualitative.Set3),
                    textinfo='label+percent',
                    hovertemplate='<b>%{label}</b><br>Bookings: %{value:,}<br>Percentage: %{percent}<extra></extra>'
                )])
                
                fig.update_layout(
                    title={
                        'text': "Distribution of Travel Classes<br><sub>Click legend to show/hide classes</sub>",
                        'x': 0.5,
                        'xanchor': 'center'
                    },
                    height=400,
                    showlegend=True,
                    legend=dict(orientation="v", yanchor="middle", y=0.5)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("**Class Insights:**")
                for idx, (cls, count) in enumerate(class_counts.head(5).items(), 1):
                    pct = (count / len(df) * 100)
                    st.write(f"**{idx}. {cls}**")
                    st.write(f"  • {count:,} bookings ({pct:.1f}%)")
                    if idx == 1:
                        st.success("🏆 Most Popular")
        
        # Enhanced Status distribution with color coding
        if 'Current Status' in df.columns:
            st.markdown("#### ✅ Booking Status Analysis")
            status_counts = df['Current Status'].value_counts().head(10)
            
            # Color code by status type
            colors = []
            for status in status_counts.index:
                status_lower = str(status).lower()
                if 'cnf' in status_lower or 'confirm' in status_lower:
                    colors.append('#2ecc71')  # Green
                elif 'wl' in status_lower or 'wait' in status_lower:
                    colors.append('#f39c12')  # Orange
                elif 'rac' in status_lower:
                    colors.append('#3498db')  # Blue
                elif 'can' in status_lower:
                    colors.append('#e74c3c')  # Red
                else:
                    colors.append('#95a5a6')  # Gray
            
            fig = go.Figure(data=[go.Bar(
                x=status_counts.values,
                y=status_counts.index,
                orientation='h',
                marker=dict(color=colors),
                text=[f"{v:,} ({v/len(df)*100:.1f}%)" for v in status_counts.values],
                textposition='outside',
                hovertemplate='<b>%{y}</b><br>Count: %{x:,}<br>Percentage: %{x:.1%}<extra></extra>'
            )])
            
            fig.update_layout(
                title="Top 10 Booking Statuses (Color-coded by type)",
                xaxis_title="Number of Bookings",
                yaxis_title="Status",
                height=500,
                showlegend=False,
                yaxis={'categoryorder': 'total ascending'}
            )
            
            # Add annotations
            fig.add_annotation(
                text="🟢 Confirmed | 🟠 Waitlist | 🔵 RAC | 🔴 Cancelled",
                xref="paper", yref="paper",
                x=0.5, y=-0.15,
                showarrow=False,
                font=dict(size=10)
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### 🚂 Train Type Analysis")
        
        if 'Train Type' in df.columns:
            # Enhanced train type distribution with insights
            st.markdown("#### 📊 Most Popular Train Types")
            train_counts = df['Train Type'].value_counts().head(10)
            train_pct = (train_counts / len(df) * 100).round(1)
            
            fig = go.Figure(data=[go.Bar(
                y=train_counts.index,
                x=train_counts.values,
                orientation='h',
                marker=dict(
                    color=train_counts.values,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Bookings")
                ),
                text=[f"{v:,}<br>({p}%)" for v, p in zip(train_counts.values, train_pct.values)],
                textposition='outside',
                hovertemplate='<b>%{y}</b><br>Bookings: %{x:,}<br>Share: %{x:.1%} of total<extra></extra>'
            )])
            
            fig.update_layout(
                title={
                    'text': f"Top 10 Train Types (Out of {df['Train Type'].nunique()} total types)",
                    'x': 0.5,
                    'xanchor': 'center'
                },
                xaxis_title="Number of Bookings",
                yaxis_title="",
                height=500,
                yaxis={'categoryorder': 'total ascending'},
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Travel time analysis with statistical insights
            if 'Travel Time' in df.columns:
                st.markdown("#### ⏱️ Travel Duration Analysis by Train Type")
                
                # Clean data
                df_time = df[df['Travel Time'].notna() & (df['Travel Time'] > 0)].copy()
                avg_time = df_time.groupby('Train Type')['Travel Time'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False).head(10)
                avg_time['mean_hours'] = avg_time['mean'] / 60
                avg_time['median_hours'] = avg_time['median'] / 60
                
                fig = go.Figure()
                
                # Add mean bar
                fig.add_trace(go.Bar(
                    name='Average Time',
                    x=avg_time.index,
                    y=avg_time['mean_hours'],
                    text=[f"{v:.1f}h" for v in avg_time['mean_hours']],
                    textposition='outside',
                    marker_color='#3498db',
                    hovertemplate='<b>%{x}</b><br>Average: %{y:.1f} hours<extra></extra>'
                ))
                
                # Add median line
                fig.add_trace(go.Scatter(
                    name='Median Time',
                    x=avg_time.index,
                    y=avg_time['median_hours'],
                    mode='lines+markers',
                    line=dict(color='#e74c3c', width=2, dash='dash'),
                    marker=dict(size=8),
                    hovertemplate='<b>%{x}</b><br>Median: %{y:.1f} hours<extra></extra>'
                ))
                
                fig.update_layout(
                    title="Average vs Median Travel Time by Train Type (in hours)",
                    xaxis_title="Train Type",
                    yaxis_title="Travel Time (hours)",
                    height=500,
                    hovermode='x unified',
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Summary stats
                col1, col2, col3 = st.columns(3)
                with col1:
                    fastest = avg_time.iloc[-1]
                    st.info(f"**⚡ Fastest:** {fastest.name}\n\n{fastest['mean_hours']:.1f} hours avg")
                with col2:
                    slowest = avg_time.iloc[0]
                    st.warning(f"**🐢 Slowest:** {slowest.name}\n\n{slowest['mean_hours']:.1f} hours avg")
                with col3:
                    overall_avg = df_time['Travel Time'].mean() / 60
                    st.success(f"**📊 Overall Average:**\n\n{overall_avg:.1f} hours")
        
        # Enhanced Class vs Train Type heatmap
        if 'Class of Travel' in df.columns and 'Train Type' in df.columns:
            st.markdown("#### 🎫 Class Preferences by Train Type (Heatmap)")
            
            cross_tab = pd.crosstab(df['Train Type'], df['Class of Travel'])
            top_trains = df['Train Type'].value_counts().head(10).index
            cross_tab_filtered = cross_tab.loc[top_trains]
            
            # Convert to percentages within each train type
            cross_tab_pct = cross_tab_filtered.div(cross_tab_filtered.sum(axis=1), axis=0) * 100
            
            fig = go.Figure(data=go.Heatmap(
                z=cross_tab_pct.values,
                x=cross_tab_pct.columns,
                y=cross_tab_pct.index,
                colorscale='RdYlGn',
                text=[[f"{val:.1f}%<br>({cross_tab_filtered.iloc[i, j]:,})" 
                       for j, val in enumerate(row)] 
                      for i, row in enumerate(cross_tab_pct.values)],
                texttemplate='%{text}',
                textfont={"size": 10},
                hovertemplate='<b>%{y}</b><br>Class: %{x}<br>Percentage: %{z:.1f}%<extra></extra>',
                colorbar=dict(title="% of<br>Bookings")
            ))
            
            fig.update_layout(
                title="Class Distribution Across Top Train Types (% within each type)",
                xaxis_title="Travel Class",
                yaxis_title="Train Type",
                height=600
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("💡 **Insight:** Darker green shows higher preference for that class on that train type. Numbers show percentage and actual count.")
    
    with tab3:
        st.markdown("### 🎫 Booking Patterns & Behavior")
        
        if 'Quota' in df.columns:
            st.markdown("#### 📋 Quota Type Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                quota_counts = df['Quota'].value_counts()
                quota_pct = (quota_counts / len(df) * 100).round(1)
                
                fig = go.Figure(data=[go.Pie(
                    labels=quota_counts.index,
                    values=quota_counts.values,
                    hole=.35,
                    marker=dict(colors=px.colors.qualitative.Pastel),
                    textinfo='label+percent',
                    hovertemplate='<b>%{label}</b><br>Bookings: %{value:,}<br>%{percent}<extra></extra>'
                )])
                
                fig.update_layout(
                    title="Distribution by Quota Type",
                    height=400,
                    annotations=[dict(text=f'Total<br>{len(df):,}', x=0.5, y=0.5, font_size=16, showarrow=False)]
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("**Quota Breakdown:**")
                for quota, count in quota_counts.items():
                    pct = (count / len(df) * 100)
                    st.metric(str(quota), f"{count:,}", delta=f"{pct:.1f}%")
        
        if 'Booking Channel' in df.columns:
            st.markdown("#### 📱 Booking Channel Preferences")
            channel_counts = df['Booking Channel'].value_counts()
            channel_pct = (channel_counts / len(df) * 100).round(1)
            
            fig = go.Figure(data=[go.Bar(
                x=channel_counts.index,
                y=channel_counts.values,
                text=[f"{v:,}<br>({p}%)" for v, p in zip(channel_counts.values, channel_pct.values)],
                textposition='outside',
                marker=dict(
                    color=['#1abc9c', '#3498db', '#9b59b6', '#e67e22'][:len(channel_counts)],
                    line=dict(color='white', width=2)
                ),
                hovertemplate='<b>%{x}</b><br>Bookings: %{y:,}<br>Share: %{customdata:.1f}%<extra></extra>',
                customdata=channel_pct.values
            )])
            
            fig.update_layout(
                title=f"Booking Channels Usage (Total: {len(df):,} bookings)",
                xaxis_title="Channel",
                yaxis_title="Number of Bookings",
                height=400,
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Channel insights
            most_popular_channel = channel_counts.index[0]
            most_popular_pct = channel_pct.values[0]
            st.success(f"🏆 **{most_popular_channel}** is the most popular channel with **{most_popular_pct}%** of all bookings!")
        
        if 'Number of Passengers' in df.columns:
            st.markdown("#### 👥 Group Size Distribution")
            
            passenger_counts = df['Number of Passengers'].value_counts().sort_index()
            
            fig = go.Figure()
            
            # Add bar chart
            fig.add_trace(go.Bar(
                x=passenger_counts.index,
                y=passenger_counts.values,
                text=[f"{v:,}" for v in passenger_counts.values],
                textposition='outside',
                marker=dict(
                    color=passenger_counts.values,
                    colorscale='Sunset',
                    showscale=True,
                    colorbar=dict(title="Frequency")
                ),
                hovertemplate='<b>%{x} passengers</b><br>Bookings: %{y:,}<extra></extra>'
            ))
            
            # Add average line
            avg_passengers = df['Number of Passengers'].mean()
            fig.add_hline(
                y=passenger_counts.mean(),
                line_dash="dash",
                line_color="red",
                annotation_text=f"Average group size: {avg_passengers:.1f}",
                annotation_position="top right"
            )
            
            fig.update_layout(
                title="How Many People Book Together?",
                xaxis_title="Number of Passengers per Booking",
                yaxis_title="Number of Bookings",
                height=450,
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Passenger insights
            solo_travelers = passenger_counts.get(1, 0)
            group_travelers = passenger_counts[passenger_counts.index > 1].sum()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Solo Travelers", f"{solo_travelers:,}", 
                         delta=f"{(solo_travelers/len(df)*100):.1f}%")
            with col2:
                st.metric("Group Bookings", f"{group_travelers:,}",
                         delta=f"{(group_travelers/len(df)*100):.1f}%")
            with col3:
                st.metric("Average Group Size", f"{avg_passengers:.2f} people")
        
        if 'Lead Time (Days)' in df.columns:
            st.markdown("#### 📅 Booking Lead Time Analysis")
            
            lead_time_clean = df['Lead Time (Days)'].dropna()
            # Don't filter out data - use all valid lead times
            lead_time_clean = lead_time_clean[lead_time_clean >= 0]
            
            # Only show analysis if we have data
            if len(lead_time_clean) > 0:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Create histogram with distribution curve
                    fig = go.Figure()
                    
                    fig.add_trace(go.Histogram(
                        x=lead_time_clean,
                        nbinsx=30,
                        name='Bookings',
                        marker_color='#3498db',
                        hovertemplate='Lead Time: %{x} days<br>Bookings: %{y}<extra></extra>'
                    ))
                    
                    # Add vertical lines for key statistics
                    mean_lead = lead_time_clean.mean()
                    median_lead = lead_time_clean.median()
                    
                    fig.add_vline(x=mean_lead, line_dash="dash", line_color="red",
                                 annotation_text=f"Mean: {mean_lead:.0f} days",
                                 annotation_position="top")
                    fig.add_vline(x=median_lead, line_dash="dash", line_color="green",
                                 annotation_text=f"Median: {median_lead:.0f} days",
                                 annotation_position="top right")
                    
                    fig.update_layout(
                        title="When Do People Book? (Days Before Journey)",
                        xaxis_title="Lead Time (Days)",
                        yaxis_title="Number of Bookings",
                        height=450,
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("**📊 Statistics:**")
                    st.metric("Average Lead Time", f"{lead_time_clean.mean():.1f} days")
                    st.metric("Median Lead Time", f"{lead_time_clean.median():.0f} days")
                    
                    # Safely get mode
                    mode_values = lead_time_clean.mode()
                    if len(mode_values) > 0:
                        st.metric("Mode (Most Common)", f"{mode_values.iloc[0]:.0f} days")
                    else:
                        st.metric("Mode (Most Common)", "N/A")
                    
                    st.metric("Min - Max", f"{lead_time_clean.min():.0f} - {lead_time_clean.max():.0f}")
                    
                    # Categorize bookings based on actual data
                    last_minute = (lead_time_clean <= 2).sum()
                    advance = (lead_time_clean > 30).sum()
                    
                    st.markdown("**📌 Categories:**")
                    st.write(f"⚡ Last-minute (≤2 days): **{last_minute:,}** ({last_minute/len(lead_time_clean)*100:.1f}%)")
                    st.write(f"📅 Advance (>30 days): **{advance:,}** ({advance/len(lead_time_clean)*100:.1f}%)")
            else:
                st.info("No valid lead time data available.")
    
    with tab4:
        st.markdown("### �️ Route & Journey Analysis")
        
        if 'Source Station' in df.columns:
            st.markdown("#### 🚉 Top Source Stations")
            
            source_counts = df['Source Station'].value_counts().head(10)
            source_pct = (source_counts / len(df) * 100).round(2)
            
            fig = go.Figure(data=[go.Bar(
                y=source_counts.index[::-1],  # Reverse for top-to-bottom
                x=source_counts.values[::-1],
                orientation='h',
                text=[f"{v:,} ({p}%)" for v, p in zip(source_counts.values[::-1], source_pct.values[::-1])],
                textposition='outside',
                marker=dict(
                    color=list(range(10, 0, -1)),
                    colorscale='Blues',
                    showscale=False,
                    line=dict(color='white', width=1.5)
                ),
                hovertemplate='<b>%{y}</b><br>Departures: %{x:,}<br>Share: %{customdata:.2f}%<extra></extra>',
                customdata=source_pct.values[::-1]
            )])
            
            fig.update_layout(
                title=f"Top 10 Departure Stations (Total departures: {len(df):,})",
                xaxis_title="Number of Departures",
                yaxis_title="Station",
                height=450,
                showlegend=False,
                margin=dict(l=150)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Top source insights
            col1, col2, col3 = st.columns(3)
            with col1:
                top_source = source_counts.index[0]
                st.success(f"🥇 **{top_source}**\n\n{source_counts.values[0]:,} departures ({source_pct.values[0]}%)")
            with col2:
                second_source = source_counts.index[1]
                st.info(f"🥈 **{second_source}**\n\n{source_counts.values[1]:,} departures ({source_pct.values[1]}%)")
            with col3:
                third_source = source_counts.index[2]
                st.warning(f"🥉 **{third_source}**\n\n{source_counts.values[2]:,} departures ({source_pct.values[2]}%)")
        
        if 'Destination Station' in df.columns:
            st.markdown("#### 🎯 Top Destination Stations")
            
            dest_counts = df['Destination Station'].value_counts().head(10)
            dest_pct = (dest_counts / len(df) * 100).round(2)
            
            fig = go.Figure(data=[go.Bar(
                y=dest_counts.index[::-1],
                x=dest_counts.values[::-1],
                orientation='h',
                text=[f"{v:,} ({p}%)" for v, p in zip(dest_counts.values[::-1], dest_pct.values[::-1])],
                textposition='outside',
                marker=dict(
                    color=list(range(10, 0, -1)),
                    colorscale='Greens',
                    showscale=False,
                    line=dict(color='white', width=1.5)
                ),
                hovertemplate='<b>%{y}</b><br>Arrivals: %{x:,}<br>Share: %{customdata:.2f}%<extra></extra>',
                customdata=dest_pct.values[::-1]
            )])
            
            fig.update_layout(
                title=f"Top 10 Arrival Stations (Total arrivals: {len(df):,})",
                xaxis_title="Number of Arrivals",
                yaxis_title="Station",
                height=450,
                showlegend=False,
                margin=dict(l=150)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Top destination insights
            col1, col2, col3 = st.columns(3)
            with col1:
                top_dest = dest_counts.index[0]
                st.success(f"🥇 **{top_dest}**\n\n{dest_counts.values[0]:,} arrivals ({dest_pct.values[0]}%)")
            with col2:
                second_dest = dest_counts.index[1]
                st.info(f"🥈 **{second_dest}**\n\n{dest_counts.values[1]:,} arrivals ({dest_pct.values[1]}%)")
            with col3:
                third_dest = dest_counts.index[2]
                st.warning(f"🥉 **{third_dest}**\n\n{dest_counts.values[2]:,} arrivals ({dest_pct.values[2]}%)")
            
            # Route popularity heatmap
            if 'Source Station' in df.columns:
                st.markdown("#### 🔥 Popular Routes (Top 20)")
                
                route_counts = df.groupby(['Source Station', 'Destination Station']).size().reset_index(name='count')
                route_counts = route_counts.nlargest(20, 'count')
                route_counts['route'] = route_counts['Source Station'] + ' → ' + route_counts['Destination Station']
                route_counts['percentage'] = (route_counts['count'] / len(df) * 100).round(2)
                
                fig = go.Figure(data=[go.Bar(
                    y=route_counts['route'][::-1],
                    x=route_counts['count'][::-1],
                    orientation='h',
                    text=[f"{cnt:,}<br>({pct}%)" for cnt, pct in zip(route_counts['count'][::-1], route_counts['percentage'][::-1])],
                    textposition='outside',
                    marker=dict(
                        color=route_counts['count'][::-1],
                        colorscale='Reds',
                        showscale=True,
                        colorbar=dict(title="Bookings"),
                        line=dict(color='white', width=1)
                    ),
                    hovertemplate='<b>%{y}</b><br>Bookings: %{x:,}<br>Share: %{customdata:.2f}%<extra></extra>',
                    customdata=route_counts['percentage'][::-1]
                )])
                
                fig.update_layout(
                    title="Most Popular Routes by Booking Volume",
                    xaxis_title="Number of Bookings",
                    yaxis_title="Route",
                    height=600,
                    margin=dict(l=200)
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        if 'Travel Distance' in df.columns:
            st.markdown("#### 📏 Travel Distance Patterns")
            
            distance_clean = pd.to_numeric(df['Travel Distance'], errors='coerce').dropna()
            distance_clean = distance_clean[(distance_clean > 0) & (distance_clean < 5000)]
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Box plot with quartile annotations
                fig = go.Figure()
                
                fig.add_trace(go.Box(
                    y=distance_clean,
                    name='Distance',
                    marker_color='#9b59b6',
                    boxmean='sd',  # Show mean and std dev
                    hovertemplate='Distance: %{y:.0f} km<extra></extra>'
                ))
                
                # Add quartile lines
                q1 = distance_clean.quantile(0.25)
                q2 = distance_clean.quantile(0.50)
                q3 = distance_clean.quantile(0.75)
                
                fig.add_hline(y=q1, line_dash="dot", line_color="blue",
                             annotation_text=f"Q1: {q1:.0f} km", annotation_position="left")
                fig.add_hline(y=q2, line_dash="dot", line_color="green",
                             annotation_text=f"Median: {q2:.0f} km", annotation_position="left")
                fig.add_hline(y=q3, line_dash="dot", line_color="orange",
                             annotation_text=f"Q3: {q3:.0f} km", annotation_position="left")
                
                fig.update_layout(
                    title="Journey Distance Distribution with Quartiles",
                    yaxis_title="Distance (km)",
                    height=450,
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("**📊 Distance Stats:**")
                st.metric("Average Distance", f"{distance_clean.mean():.0f} km")
                st.metric("Median Distance", f"{distance_clean.median():.0f} km")
                st.metric("Shortest Journey", f"{distance_clean.min():.0f} km")
                st.metric("Longest Journey", f"{distance_clean.max():.0f} km")
                
                # Distance categories
                short = (distance_clean <= 300).sum()
                medium = ((distance_clean > 300) & (distance_clean <= 800)).sum()
                long = (distance_clean > 800).sum()
                
                st.markdown("**📏 Journey Types:**")
                st.write(f"🏃 Short (≤300 km): **{short:,}** ({short/len(distance_clean)*100:.1f}%)")
                st.write(f"🚶 Medium (300-800 km): **{medium:,}** ({medium/len(distance_clean)*100:.1f}%)")
                st.write(f"🚀 Long (>800 km): **{long:,}** ({long/len(distance_clean)*100:.1f}%)")
    
    with tab5:
        st.markdown("### 📅 Time-Based Trends & Patterns")
        
        if 'Booking Date' in df.columns:
            df_time = df[df['Booking Date'].notna()].copy()
            
            if len(df_time) > 0:
                # Extract time components
                df_time['Year'] = df_time['Booking Date'].dt.year
                df_time['Month'] = df_time['Booking Date'].dt.month
                df_time['MonthName'] = df_time['Booking Date'].dt.strftime('%B')
                df_time['DayOfWeek'] = df_time['Booking Date'].dt.day_name()
                
                # Monthly trends
                st.markdown("#### 📈 Monthly Booking Trends")
                
                month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                              'July', 'August', 'September', 'October', 'November', 'December']
                monthly_bookings = df_time.groupby('MonthName').size().reindex(month_order, fill_value=0)
                monthly_pct = (monthly_bookings / monthly_bookings.sum() * 100).round(1)
                
                fig = go.Figure()
                
                # Add area chart
                fig.add_trace(go.Scatter(
                    x=monthly_bookings.index,
                    y=monthly_bookings.values,
                    mode='lines+markers+text',
                    name='Bookings',
                    line=dict(color='#00CC96', width=3),
                    marker=dict(size=10, symbol='circle'),
                    text=[f"{v:,}" for v in monthly_bookings.values],
                    textposition='top center',
                    fill='tozeroy',
                    fillcolor='rgba(0, 204, 150, 0.2)',
                    hovertemplate='<b>%{x}</b><br>Bookings: %{y:,}<br>Share: %{customdata:.1f}%<extra></extra>',
                    customdata=monthly_pct.values
                ))
                
                # Add average line
                avg_monthly = monthly_bookings.mean()
                fig.add_hline(
                    y=avg_monthly,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Average: {avg_monthly:.0f} bookings/month",
                    annotation_position="top right"
                )
                
                fig.update_layout(
                    title=f"Monthly Booking Volume (Total: {monthly_bookings.sum():,} bookings)",
                    xaxis_title="Month",
                    yaxis_title="Number of Bookings",
                    height=450,
                    showlegend=False,
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Monthly insights
                peak_month = monthly_bookings.idxmax()
                low_month = monthly_bookings.idxmin()
                peak_value = monthly_bookings.max()
                low_value = monthly_bookings.min()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.success(f"📈 **Peak Month**\n\n**{peak_month}**: {peak_value:,} bookings ({monthly_pct[peak_month]}%)")
                with col2:
                    st.metric("Average/Month", f"{avg_monthly:.0f}", 
                             help="Mean bookings per month across all months")
                with col3:
                    st.error(f"📉 **Slowest Month**\n\n**{low_month}**: {low_value:,} bookings ({monthly_pct[low_month]}%)")
                
                # Day of week analysis
                st.markdown("#### 📆 Booking Distribution by Day of Week")
                
                day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                day_bookings = df_time.groupby('DayOfWeek').size().reindex(day_order, fill_value=0)
                day_pct = (day_bookings / day_bookings.sum() * 100).round(1)
                
                # Color weekends differently
                colors = ['#636EFA' if day not in ['Saturday', 'Sunday'] else '#FFA15A' 
                         for day in day_order]
                
                fig = go.Figure(data=[go.Bar(
                    x=day_bookings.index,
                    y=day_bookings.values,
                    text=[f"{v:,}<br>({p}%)" for v, p in zip(day_bookings.values, day_pct.values)],
                    textposition='outside',
                    marker=dict(
                        color=colors,
                        line=dict(color='white', width=2)
                    ),
                    hovertemplate='<b>%{x}</b><br>Bookings: %{y:,}<br>Share: %{customdata:.1f}%<extra></extra>',
                    customdata=day_pct.values
                )])
                
                # Add average line
                avg_daily = day_bookings.mean()
                fig.add_hline(
                    y=avg_daily,
                    line_dash="dash",
                    line_color="green",
                    annotation_text=f"Average: {avg_daily:.0f}",
                    annotation_position="top left"
                )
                
                fig.update_layout(
                    title="Which Days Are Busiest? (🔵 Weekdays | 🟠 Weekends)",
                    xaxis_title="Day of Week",
                    yaxis_title="Number of Bookings",
                    height=450,
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Day insights
                busiest_day = day_bookings.idxmax()
                quietest_day = day_bookings.idxmin()
                weekday_bookings = day_bookings[['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']].sum()
                weekend_bookings = day_bookings[['Saturday', 'Sunday']].sum()
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Busiest Day", busiest_day, delta=f"{day_bookings[busiest_day]:,}")
                with col2:
                    st.metric("Quietest Day", quietest_day, delta=f"{day_bookings[quietest_day]:,}")
                with col3:
                    st.metric("Weekday Total", f"{weekday_bookings:,}",
                             delta=f"{weekday_bookings/day_bookings.sum()*100:.1f}%")
                with col4:
                    st.metric("Weekend Total", f"{weekend_bookings:,}",
                             delta=f"{weekend_bookings/day_bookings.sum()*100:.1f}%")
        
        if 'Holiday or Peak Season' in df.columns:
            st.markdown("#### 🎉 Peak Season vs Regular Period Analysis")
            
            season_counts = df['Holiday or Peak Season'].value_counts()
            season_pct = (season_counts / len(df) * 100).round(1)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Enhanced donut chart
                fig = go.Figure(data=[go.Pie(
                    labels=season_counts.index,
                    values=season_counts.values,
                    hole=0.5,
                    marker=dict(colors=['#FF6B6B', '#4ECDC4']),
                    textinfo='label+percent',
                    hovertemplate='<b>%{label}</b><br>Bookings: %{value:,}<br>%{percent}<extra></extra>'
                )])
                
                fig.update_layout(
                    title=f"Bookings: Peak vs Regular (Total: {len(df):,})",
                    height=400,
                    annotations=[dict(
                        text=f'Total<br>{len(df):,}<br>bookings',
                        x=0.5, y=0.5,
                        font_size=14,
                        showarrow=False
                    )]
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("**📊 Season Breakdown:**")
                for season, count in season_counts.items():
                    pct = (count / len(df) * 100)
                    if "Peak" in str(season) or "Holiday" in str(season):
                        st.error(f"🎉 **{season}**\n\n{count:,} bookings\n\n({pct:.1f}%)")
                    else:
                        st.info(f"📅 **{season}**\n\n{count:,} bookings\n\n({pct:.1f}%)")
                
                # Additional insights
                if len(season_counts) >= 2:
                    ratio = season_counts.values[0] / season_counts.values[1]
                    st.markdown(f"**📈 Ratio:** {ratio:.2f}:1")
                    
                    if ratio > 1.5:
                        st.warning("⚠️ High seasonal variation - consider dynamic pricing!")
                    else:
                        st.success("✅ Relatively balanced distribution")

def main():
    # Header
    st.markdown('<h1 class="main-header">🚂 Railway Booking Predictor (DEMO MODE)</h1>', unsafe_allow_html=True)
    st.warning("⚠️ **DEMO MODE**: Using simplified prediction logic. For full ML predictions, please use Python 3.11 or 3.12 to train the model.")
    
    # Add navigation
    page = st.sidebar.radio("📍 Navigate", ["🔮 Predictions", "📊 Data Visualizations"])
    
    if page == "📊 Data Visualizations":
        # Load and show visualizations
        with st.spinner("Loading data..."):
            df, error = load_data()
        
        if error:
            st.error(f"❌ Error loading data: {error}")
            st.info("Make sure 'Railway Ticket Confirmation.csv.csv' exists in the project directory.")
        elif df is not None:
            show_data_visualizations(df)
        return
    
    # Prediction page (existing code)
    # Sidebar for input
    st.sidebar.header("📋 Booking Details")
    
    # Travel Class
    class_of_travel = st.sidebar.selectbox(
        "Class of Travel",
        options=['1AC', '2AC', '3AC', 'SL', 'CC', 'EC'],
        index=2
    )
    
    # Quota
    quota = st.sidebar.selectbox(
        "Quota",
        options=['GENERAL', 'TATKAL', 'PREMIUM_TATKAL', 'LADIES', 'SENIOR_CITIZEN'],
        index=0
    )
    
    # Train Type
    train_type = st.sidebar.selectbox(
        "Train Type",
        options=['Superfast', 'Express', 'Mail', 'Passenger', 'Rajdhani', 'Shatabdi', 'Duronto'],
        index=0
    )
    
    # Booking Channel
    booking_channel = st.sidebar.selectbox(
        "Booking Channel",
        options=['Web', 'Mobile', 'Counter', 'Agent'],
        index=0
    )
    
    # Station details
    st.sidebar.subheader("🚉 Journey Details")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        source_station = st.text_input(
            "Source Station",
            value="DELHI"
        ).upper().strip()
    
    with col2:
        destination_station = st.text_input(
            "Destination Station",
            value="MUMBAI"
        ).upper().strip()
    
    # Travel details
    travel_distance = st.sidebar.slider(
        "Travel Distance (km)",
        min_value=10,
        max_value=4000,
        value=1400,
        step=10
    )
    
    num_passengers = st.sidebar.number_input(
        "Number of Passengers",
        min_value=1,
        max_value=6,
        value=2
    )
    
    # Date selection
    st.sidebar.subheader("📅 Booking Timeline")
    
    booking_date = st.sidebar.date_input(
        "Booking Date",
        value=datetime.now()
    )
    
    journey_date = st.sidebar.date_input(
        "Journey Date",
        value=datetime.now() + timedelta(days=15)
    )
    
    lead_time_days = (journey_date - booking_date).days
    
    if lead_time_days < 0:
        st.sidebar.error("Journey date must be after booking date!")
        lead_time_days = 0
    else:
        st.sidebar.info(f"Lead Time: {lead_time_days} days")
    
    # Additional parameters
    st.sidebar.subheader("🎫 Additional Information")
    
    seat_availability = st.sidebar.number_input(
        "Seat Availability",
        min_value=0,
        max_value=500,
        value=45
    )
    
    number_of_stations = st.sidebar.slider(
        "Number of Stations",
        min_value=2,
        max_value=100,
        value=12
    )
    
    travel_time = st.sidebar.slider(
        "Travel Time (minutes)",
        min_value=30,
        max_value=3000,
        value=960,
        step=30
    )
    
    # Predict button
    predict_button = st.sidebar.button("🔮 Predict", use_container_width=True)
    
    # Main content area
    if predict_button:
        if not source_station or len(source_station) < 2:
            st.error("Please enter a valid source station")
            return
        
        if not destination_station or len(destination_station) < 2:
            st.error("Please enter a valid destination station")
            return
        
        if source_station == destination_station:
            st.error("Source and destination must be different!")
            return
        
        # Prepare input
        input_dict = {
            'Class of Travel': class_of_travel,
            'Quota': quota,
            'Train Type': train_type,
            'Booking Channel': booking_channel,
            'Source Station': source_station,
            'Destination Station': destination_station,
            'travel_distance': travel_distance,
            'num_passengers': num_passengers,
            'lead_time_days': lead_time_days,
            'seat_availability': seat_availability,
            'number_of_stations': number_of_stations,
            'travel_time': travel_time
        }
        
        # Get demo predictions
        result = compute_demo_predictions(input_dict)
        
        st.markdown("---")
        st.markdown("## 📊 Prediction Results")
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="🎯 Confirmation Probability",
                value=f"{result['confirmation_probability']*100:.1f}%",
                delta="High" if result['confirmation_probability'] > 0.7 else "Low"
            )
        
        with col2:
            st.metric(
                label="⚠️ Cancellation Risk",
                value=f"{result['cancellation_probability']*100:.1f}%",
                delta="High" if result['cancellation_probability'] > 0.5 else "Low",
                delta_color="inverse"
            )
        
        with col3:
            st.metric(
                label="💰 Predicted Fare",
                value=f"₹{result['predicted_future_fare']:.2f}"
            )
        
        # Gauge charts
        st.markdown("---")
        st.markdown("### 📈 Visual Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = create_gauge_chart(
                result['confirmation_probability'],
                "Confirmation Probability"
            )
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = create_gauge_chart(
                result['cancellation_probability'],
                "Cancellation Risk"
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        # Recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommendations")
        
        conf_prob = result['confirmation_probability']
        canc_prob = result['cancellation_probability']
        
        if conf_prob > 0.8:
            st.success("✅ **High confirmation chance!** Your booking is likely to be confirmed.")
        elif conf_prob > 0.5:
            st.warning("⚠️ **Moderate confirmation chance.** Consider booking a backup or checking alternate trains.")
        else:
            st.error("❌ **Low confirmation chance.** We recommend looking for alternative options.")
        
        if canc_prob > 0.6:
            st.warning("⚠️ **High cancellation risk detected.** Consider flexible booking options.")
        elif canc_prob > 0.3:
            st.info("ℹ️ **Moderate cancellation risk.** Keep an eye on your booking status.")
        else:
            st.success("✅ **Low cancellation risk.** Your booking appears stable.")
        
        # Journey summary
        st.markdown("---")
        st.markdown("### 📋 Journey Summary")
        
        summary_data = {
            "Parameter": [
                "Route",
                "Class",
                "Train Type",
                "Quota",
                "Passengers",
                "Distance",
                "Travel Time",
                "Lead Time",
                "Booking Channel"
            ],
            "Value": [
                f"{source_station} → {destination_station}",
                str(class_of_travel),
                str(train_type),
                str(quota),
                str(num_passengers),
                f"{travel_distance} km",
                f"{travel_time // 60}h {travel_time % 60}m",
                f"{lead_time_days} days",
                str(booking_channel)
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
    
    else:
        st.info("👈 Please fill in the booking details in the sidebar and click **Predict**")
        
        st.markdown("---")
        st.markdown("## ⚠️ About Demo Mode")
        st.warning("""
        **This is running in DEMO MODE** because the ML model couldn't be trained due to Python 3.13 compatibility issues with TensorFlow.
        
        **To use the full ML model:**
        1. Install Python 3.11 or 3.12 (TensorFlow doesn't support Python 3.13 yet)
        2. Create a new virtual environment with that Python version
        3. Install dependencies: `pip install -r requirements.txt`
        4. Train the model: `python railway_model\\pipeline.py --csv "Railway Ticket Confirmation.csv.csv" --save-dir models`
        5. Run the full app: `streamlit run streamlit_app.py`
        
        **Demo predictions use simple rules based on:**
        - Quota type (General vs Tatkal)
        - Lead time (days before journey)
        - Seat availability
        - Travel class
        
        These are approximations and NOT as accurate as the trained ML model!
        """)

if __name__ == "__main__":
    main()
