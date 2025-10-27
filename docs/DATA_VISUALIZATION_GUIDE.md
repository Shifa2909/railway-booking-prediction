# 📊 Data Visualizations Guide

## Overview

The Railway Booking Predictor now includes comprehensive data visualizations to help you understand booking patterns, trends, and insights from your railway booking dataset!

## 🎯 How to Access Visualizations

### **Open the App:**
```powershell
streamlit run streamlit_app_demo.py --server.port 8503
```

**Or use the quick launcher:**
```powershell
.\run_streamlit.cmd
```

**Then navigate to:** http://localhost:8503

### **In the App:**
1. Look at the **sidebar**
2. Click on **"📊 Data Visualizations"**
3. Explore the 5 different tabs!

---

## 📈 Visualization Tabs

### 1️⃣ **Overview Tab**
**What you'll see:**
- **Key Metrics Dashboard**
  - Total bookings
  - Total passengers
  - Number of travel classes
  - Number of train types

- **Class Distribution Pie Chart**
  - Visual breakdown of bookings by travel class (1AC, 2AC, 3AC, SL, etc.)
  - Interactive: Hover to see exact percentages

- **Booking Status Bar Chart**
  - Top 10 booking statuses
  - Shows confirmed, waitlisted, cancelled bookings

**Insights you can gain:**
- Which travel class is most popular?
- What percentage of bookings get confirmed?
- Overall booking trends

---

### 2️⃣ **Train Analysis Tab**
**What you'll see:**
- **Train Type Distribution**
  - Horizontal bar chart showing top 10 train types
  - Superfast, Express, Mail, Rajdhani, etc.

- **Average Travel Time by Train Type**
  - Which trains are fastest/slowest
  - Color-coded for easy understanding

- **Class Distribution across Train Types**
  - Stacked bar chart
  - See which classes are popular on which train types

**Insights you can gain:**
- Which train types are most booked?
- Average journey duration by train type
- Preferred class for each train type

---

### 3️⃣ **Booking Patterns Tab**
**What you'll see:**
- **Quota Distribution Pie Chart**
  - General, Tatkal, Premium Tatkal, Ladies, Senior Citizen
  - Shows booking distribution across quota types

- **Booking Channel Preferences**
  - Web, Mobile, Counter, Agent
  - Bar chart showing channel popularity

- **Passenger Count Distribution**
  - How many people typically book together
  - Most common group sizes

- **Lead Time Analysis**
  - Histogram showing how far in advance people book
  - Statistics: Average, median, min, max lead time

**Insights you can gain:**
- Are people booking last-minute (Tatkal) or in advance?
- Which booking channel is most popular?
- Do people prefer solo travel or group bookings?
- How many days before journey do people typically book?

---

### 4️⃣ **Route Analysis Tab**
**What you'll see:**
- **Top 15 Source Stations**
  - Horizontal bar chart
  - Which stations have the most outgoing bookings

- **Top 15 Destination Stations**
  - Which cities are most popular destinations

- **Travel Distance Distribution**
  - Histogram showing journey lengths
  - Statistics: Average, median, maximum distance

**Insights you can gain:**
- Which are the busiest source stations?
- Most popular travel destinations
- Typical journey distances
- Short-haul vs long-haul travel patterns

---

### 5️⃣ **Time Trends Tab**
**What you'll see:**
- **Monthly Booking Trends**
  - Line chart across all months
  - Seasonal patterns and peak booking periods

- **Day of Week Analysis**
  - Which days see most bookings?
  - Monday through Sunday comparison

- **Peak Season vs Regular**
  - Pie chart showing holiday/peak season bookings
  - vs regular period bookings

**Insights you can gain:**
- When is peak booking season?
- Which months have highest/lowest bookings?
- Do people prefer booking on specific days?
- Impact of holidays on booking volume

---

## 🎨 Interactive Features

All charts are **interactive**! You can:

✅ **Hover** over any element to see exact values  
✅ **Zoom** in/out on charts  
✅ **Pan** across data  
✅ **Click legends** to hide/show specific data series  
✅ **Download** charts as PNG images  

---

## 📊 Chart Types Used

| Chart Type | Purpose | Where Used |
|------------|---------|------------|
| **Pie Chart** | Show proportions | Class distribution, Quota, Channels |
| **Bar Chart** | Compare categories | Train types, Stations, Status |
| **Histogram** | Show distributions | Lead time, Distance, Passengers |
| **Line Chart** | Show trends over time | Monthly bookings |
| **Stacked Bar** | Compare subcategories | Class by Train Type |
| **Box Plot** | Show statistical distribution | Fare predictions (batch) |

---

## 💡 Tips for Analysis

### **Finding Patterns:**
1. **Start with Overview** to get the big picture
2. **Dive into Train Analysis** for operational insights
3. **Check Booking Patterns** for customer behavior
4. **Explore Routes** for geographic trends
5. **Review Time Trends** for seasonal patterns

### **Making Business Decisions:**
- **Low lead time?** → Consider promoting advance bookings
- **Popular routes?** → Add more trains on those routes
- **Peak seasons?** → Adjust pricing and capacity
- **Channel preferences?** → Invest in popular channels
- **Train type popularity?** → Optimize train allocation

### **Identifying Opportunities:**
- Underserved routes (low booking destinations)
- Underutilized train types
- Off-peak periods for promotions
- Class preferences by route
- Booking channel optimization

---

## 🔧 Customization Options

Want to add more visualizations? Here's how:

### **Add a New Chart:**
1. Open `streamlit_app_demo.py`
2. Find the `show_data_visualizations()` function
3. Add your chart in the appropriate tab
4. Use Plotly Express: `px.bar()`, `px.line()`, `px.scatter()`, etc.

### **Example - Add Scatter Plot:**
```python
if 'Travel Distance' in df.columns and 'Travel Time' in df.columns:
    fig = px.scatter(
        df,
        x='Travel Distance',
        y='Travel Time',
        title="Distance vs Travel Time",
        trendline="ols"  # Add trend line
    )
    st.plotly_chart(fig, use_container_width=True)
```

---

## 📈 Sample Insights from 30,000 Bookings

Based on typical railway data patterns:

### **Class Distribution:**
- Sleeper (SL): ~35-40%
- 3AC: ~25-30%
- 2AC: ~15-20%
- 1AC: ~5-10%
- Others: ~10-15%

### **Booking Patterns:**
- Average lead time: 15-20 days
- Peak booking months: April-May, October-December
- Most popular: Web booking (~60-70%)
- Tatkal bookings: ~15-20%

### **Routes:**
- Top routes typically cover 800-1500 km
- Major stations: Delhi, Mumbai, Bangalore, Chennai
- Peak travel: Weekends and holidays

---

## 🎯 Use Cases

### **For Passengers:**
- Identify best times to book for better prices
- See popular routes and alternatives
- Understand booking confirmation patterns

### **For Railway Operations:**
- Optimize train scheduling based on demand
- Identify capacity constraints
- Plan seasonal adjustments
- Improve resource allocation

### **For Data Analysts:**
- Spot trends and anomalies
- Build predictive models
- Generate business insights
- Create reports and dashboards

---

## 🚀 Advanced Features

### **Batch Predictions with Visualizations:**
1. Go to batch prediction mode
2. Upload your CSV
3. Get predictions PLUS:
   - Confirmation probability distribution
   - Cancellation risk distribution
   - Fare distribution box plot
   - Recommendation breakdown pie chart

### **Export Options:**
- Download prediction results as CSV
- Save charts as PNG images (hover → camera icon)
- Copy data from interactive tables

---

## 📝 Data Requirements

For best visualizations, your CSV should include:
- ✅ Class of Travel
- ✅ Train Type
- ✅ Booking Date
- ✅ Date of Journey
- ✅ Source/Destination Stations
- ✅ Travel Distance
- ✅ Current Status
- ✅ Quota
- ✅ Booking Channel
- ✅ Number of Passengers

**Missing columns?** No problem! The app handles missing data gracefully.

---

## 🎉 Next Steps

1. **Explore the data** using all 5 tabs
2. **Make predictions** using the Predictions page
3. **Compare results** - see if high-demand routes have lower confirmation rates
4. **Identify patterns** that could improve booking strategies

---

## 🔍 Troubleshooting

**Charts not loading?**
- Ensure CSV file exists: `Railway Ticket Confirmation.csv.csv`
- Check file is in project root directory
- Verify data has required columns

**Performance issues?**
- Dataset too large? The app caches data for speed
- Refresh page if visualizations seem stuck

**Want more charts?**
- See customization section above
- Check Plotly documentation: https://plotly.com/python/

---

## 📚 Resources

- **Plotly Docs**: https://plotly.com/python/
- **Streamlit Docs**: https://docs.streamlit.io/
- **Pandas Visualization**: https://pandas.pydata.org/docs/user_guide/visualization.html

---

**Enjoy exploring your data! 📊✨**

For questions or issues, refer to the main README.md or QUICK_START_GUIDE.md
