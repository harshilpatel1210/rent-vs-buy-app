from flask import Flask, render_template, request, jsonify
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.utils
import json
import re

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────
STATE_FIPS = {
    "AL":"01","AK":"02","AZ":"04","AR":"05","CA":"06","CO":"08","CT":"09",
    "DE":"10","DC":"11","FL":"12","GA":"13","HI":"15","ID":"16","IL":"17",
    "IN":"18","IA":"19","KS":"20","KY":"21","LA":"22","ME":"23","MD":"24",
    "MA":"25","MI":"26","MN":"27","MS":"28","MO":"29","MT":"30","NE":"31",
    "NV":"32","NH":"33","NJ":"34","NM":"35","NY":"36","NC":"37","ND":"38",
    "OH":"39","OK":"40","OR":"41","PA":"42","RI":"44","SC":"45","SD":"46",
    "TN":"47","TX":"48","UT":"49","VT":"50","VA":"51","WA":"53","WV":"54",
    "WI":"55","WY":"56"
}
STATE_NAMES = {
    "AL":"Alabama","AK":"Alaska","AZ":"Arizona","AR":"Arkansas","CA":"California",
    "CO":"Colorado","CT":"Connecticut","DE":"Delaware","DC":"District of Columbia",
    "FL":"Florida","GA":"Georgia","HI":"Hawaii","ID":"Idaho","IL":"Illinois",
    "IN":"Indiana","IA":"Iowa","KS":"Kansas","KY":"Kentucky","LA":"Louisiana",
    "ME":"Maine","MD":"Maryland","MA":"Massachusetts","MI":"Michigan","MN":"Minnesota",
    "MS":"Mississippi","MO":"Missouri","MT":"Montana","NE":"Nebraska","NV":"Nevada",
    "NH":"New Hampshire","NJ":"New Jersey","NM":"New Mexico","NY":"New York",
    "NC":"North Carolina","ND":"North Dakota","OH":"Ohio","OK":"Oklahoma",
    "OR":"Oregon","PA":"Pennsylvania","RI":"Rhode Island","SC":"South Carolina",
    "SD":"South Dakota","TN":"Tennessee","TX":"Texas","UT":"Utah","VT":"Vermont",
    "VA":"Virginia","WA":"Washington","WV":"West Virginia","WI":"Wisconsin","WY":"Wyoming"
}
COUNTY_PRICES = {
    "34003":(748000,0.075),"34013":(520000,0.065),"34017":(480000,0.060),
    "34031":(430000,0.060),"34039":(490000,0.065),"34023":(470000,0.060),
    "34025":(620000,0.070),"34029":(380000,0.055),"34007":(280000,0.045),
    "34005":(340000,0.050),"34027":(640000,0.070),"34035":(610000,0.068),
    "34019":(370000,0.050),"34021":(290000,0.045),"34033":(420000,0.058),
    "34037":(390000,0.055),"34041":(320000,0.048),
    "36061":(1200000,0.030),"36047":(780000,0.040),"36081":(620000,0.038),
    "36005":(390000,0.035),"36085":(560000,0.040),"36059":(690000,0.045),
    "36103":(580000,0.048),"36119":(720000,0.042),"36071":(380000,0.052),
    "36087":(520000,0.045),
    "06037":(870000,0.045),"06073":(870000,0.048),"06085":(1650000,0.042),
    "06001":(1100000,0.044),"06075":(1350000,0.038),"06059":(960000,0.046),
    "06065":(520000,0.055),"06071":(450000,0.052),"06013":(890000,0.043),
    "06081":(1800000,0.040),
    "48201":(310000,0.060),"48113":(340000,0.062),"48453":(570000,0.055),
    "48029":(280000,0.058),"48439":(360000,0.060),"48121":(480000,0.065),
    "48085":(520000,0.063),"48157":(340000,0.060),
    "12086":(620000,0.065),"12011":(530000,0.063),"12095":(390000,0.068),
    "12057":(390000,0.066),"12099":(550000,0.062),"12009":(350000,0.060),
    "12031":(310000,0.058),
    "17031":(350000,0.030),"17043":(390000,0.032),"17197":(290000,0.030),
    "17097":(380000,0.031),
    "25025":(780000,0.050),"25017":(720000,0.052),"25021":(650000,0.050),
    "25023":(540000,0.048),
    "53033":(820000,0.055),"53061":(630000,0.052),"53053":(480000,0.050),
    "13121":(390000,0.065),"13067":(430000,0.063),"13089":(340000,0.060),
    "13135":(370000,0.062),
    "42101":(240000,0.040),"42091":(480000,0.045),"42017":(420000,0.043),
    "42045":(380000,0.042),"42003":(220000,0.038),
    "08031":(570000,0.055),"08059":(520000,0.053),"08005":(490000,0.052),
    "08035":(680000,0.056),
    "04013":(430000,0.060),"04019":(310000,0.055),
    "32003":(430000,0.058),"32031":(480000,0.055),
    "41051":(520000,0.048),"41067":(470000,0.046),
    "26163":(210000,0.038),"26125":(380000,0.042),
    "27053":(390000,0.045),"27123":(310000,0.042),
    "37119":(410000,0.065),"37183":(450000,0.068),
    "51059":(680000,0.055),"51013":(720000,0.053),
    "24031":(590000,0.050),"24033":(390000,0.048),
    "24005":(390000,0.048),"24510":(210000,0.040),
    "39049":(270000,0.042),"39035":(180000,0.038),"39061":(260000,0.040),
    "47037":(430000,0.065),"47157":(220000,0.045),
    "29189":(280000,0.040),"29095":(260000,0.042),
}
STATE_APPRECIATION = {
    "34":0.075,"36":0.055,"06":0.045,"48":0.060,"12":0.065,"25":0.050,
    "17":0.030,"39":0.040,"42":0.040,"53":0.055,"08":0.055,"04":0.060,
    "13":0.065,"37":0.065,"51":0.055,"24":0.050,"47":0.055,"26":0.038,
    "27":0.045,"32":0.055,"41":0.048,"29":0.040,
}
INDIA_STATES_DATA = {
    "Maharashtra":    ["Mumbai","Pune","Nagpur","Thane","Nashik"],
    "Karnataka":      ["Bengaluru","Mysuru","Hubli","Mangaluru"],
    "Tamil Nadu":     ["Chennai","Coimbatore","Madurai","Trichy"],
    "Telangana":      ["Hyderabad","Warangal","Karimnagar"],
    "Delhi NCR":      ["New Delhi","Gurgaon","Noida","Faridabad","Ghaziabad"],
    "West Bengal":    ["Kolkata","Howrah","Siliguri"],
    "Gujarat":        ["Ahmedabad","Surat","Vadodara","Rajkot"],
    "Rajasthan":      ["Jaipur","Jodhpur","Udaipur","Kota"],
    "Uttar Pradesh":  ["Lucknow","Kanpur","Agra","Varanasi","Prayagraj"],
    "Punjab":         ["Chandigarh","Ludhiana","Amritsar","Jalandhar"],
    "Madhya Pradesh": ["Bhopal","Indore","Jabalpur","Gwalior"],
    "Kerala":         ["Kochi","Thiruvananthapuram","Kozhikode","Thrissur"],
    "Andhra Pradesh": ["Visakhapatnam","Vijayawada","Tirupati"],
    "Haryana":        ["Gurugram","Faridabad","Ambala","Hisar"],
}
INDIA_CITY_DATA = {
    "Mumbai":            {"price":15000000,"rent":55000,"appr":0.070,"tax":0.0025},
    "Pune":              {"price":7500000, "rent":25000,"appr":0.085,"tax":0.0020},
    "Nagpur":            {"price":4500000, "rent":12000,"appr":0.065,"tax":0.0015},
    "Thane":             {"price":9000000, "rent":28000,"appr":0.075,"tax":0.0022},
    "Nashik":            {"price":3800000, "rent":10000,"appr":0.060,"tax":0.0015},
    "Bengaluru":         {"price":10000000,"rent":35000,"appr":0.090,"tax":0.0020},
    "Mysuru":            {"price":4000000, "rent":12000,"appr":0.065,"tax":0.0015},
    "Hubli":             {"price":2800000, "rent":8000, "appr":0.055,"tax":0.0012},
    "Mangaluru":         {"price":3500000, "rent":10000,"appr":0.060,"tax":0.0015},
    "Chennai":           {"price":8000000, "rent":28000,"appr":0.075,"tax":0.0018},
    "Coimbatore":        {"price":4500000, "rent":14000,"appr":0.070,"tax":0.0015},
    "Madurai":           {"price":3000000, "rent":8500, "appr":0.055,"tax":0.0012},
    "Trichy":            {"price":2800000, "rent":7500, "appr":0.050,"tax":0.0012},
    "Hyderabad":         {"price":9000000, "rent":30000,"appr":0.095,"tax":0.0020},
    "Warangal":          {"price":2500000, "rent":7000, "appr":0.055,"tax":0.0012},
    "Karimnagar":        {"price":2200000, "rent":6000, "appr":0.050,"tax":0.0010},
    "New Delhi":         {"price":14000000,"rent":45000,"appr":0.065,"tax":0.0015},
    "Gurgaon":           {"price":14000000,"rent":40000,"appr":0.080,"tax":0.0018},
    "Noida":             {"price":9000000, "rent":25000,"appr":0.075,"tax":0.0015},
    "Faridabad":         {"price":5500000, "rent":15000,"appr":0.060,"tax":0.0012},
    "Ghaziabad":         {"price":5000000, "rent":14000,"appr":0.065,"tax":0.0012},
    "Kolkata":           {"price":5500000, "rent":18000,"appr":0.060,"tax":0.0015},
    "Howrah":            {"price":3500000, "rent":10000,"appr":0.050,"tax":0.0012},
    "Siliguri":          {"price":2800000, "rent":8000, "appr":0.055,"tax":0.0010},
    "Ahmedabad":         {"price":5500000, "rent":16000,"appr":0.075,"tax":0.0015},
    "Surat":             {"price":4500000, "rent":13000,"appr":0.070,"tax":0.0012},
    "Vadodara":          {"price":3800000, "rent":10000,"appr":0.065,"tax":0.0012},
    "Rajkot":            {"price":3200000, "rent":9000, "appr":0.060,"tax":0.0010},
    "Jaipur":            {"price":5000000, "rent":14000,"appr":0.070,"tax":0.0015},
    "Jodhpur":           {"price":3000000, "rent":8000, "appr":0.055,"tax":0.0012},
    "Udaipur":           {"price":3500000, "rent":9000, "appr":0.060,"tax":0.0012},
    "Kota":              {"price":2500000, "rent":7000, "appr":0.050,"tax":0.0010},
    "Lucknow":           {"price":5000000, "rent":14000,"appr":0.070,"tax":0.0012},
    "Kanpur":            {"price":3500000, "rent":9000, "appr":0.055,"tax":0.0010},
    "Agra":              {"price":3000000, "rent":8000, "appr":0.050,"tax":0.0010},
    "Varanasi":          {"price":3200000, "rent":8500, "appr":0.055,"tax":0.0010},
    "Prayagraj":         {"price":2800000, "rent":7500, "appr":0.050,"tax":0.0010},
    "Chandigarh":        {"price":7000000, "rent":20000,"appr":0.065,"tax":0.0015},
    "Ludhiana":          {"price":4500000, "rent":12000,"appr":0.060,"tax":0.0012},
    "Amritsar":          {"price":3800000, "rent":10000,"appr":0.055,"tax":0.0012},
    "Jalandhar":         {"price":3500000, "rent":9000, "appr":0.055,"tax":0.0010},
    "Bhopal":            {"price":4500000, "rent":12000,"appr":0.065,"tax":0.0012},
    "Indore":            {"price":5500000, "rent":15000,"appr":0.080,"tax":0.0015},
    "Jabalpur":          {"price":2800000, "rent":7500, "appr":0.050,"tax":0.0010},
    "Gwalior":           {"price":2500000, "rent":7000, "appr":0.050,"tax":0.0010},
    "Kochi":             {"price":7000000, "rent":22000,"appr":0.070,"tax":0.0015},
    "Thiruvananthapuram":{"price":5000000, "rent":15000,"appr":0.060,"tax":0.0012},
    "Kozhikode":         {"price":4000000, "rent":11000,"appr":0.060,"tax":0.0012},
    "Thrissur":          {"price":4500000, "rent":12000,"appr":0.060,"tax":0.0012},
    "Visakhapatnam":     {"price":5500000, "rent":16000,"appr":0.070,"tax":0.0015},
    "Vijayawada":        {"price":4500000, "rent":13000,"appr":0.065,"tax":0.0012},
    "Tirupati":          {"price":3500000, "rent":9500, "appr":0.060,"tax":0.0012},
    "Gurugram":          {"price":14000000,"rent":42000,"appr":0.082,"tax":0.0018},
    "Ambala":            {"price":3500000, "rent":9000, "appr":0.055,"tax":0.0010},
    "Hisar":             {"price":2800000, "rent":7500, "appr":0.050,"tax":0.0010},
}
MARKET_RENTS = {
    "36061":[4053,5481,7631,12192,20000],"36047":[2200,2800,3500,5000,7000],
    "36081":[1900,2400,3000,4200,6000],  "36005":[1600,2000,2600,3500,5000],
    "36085":[1500,1800,2300,3200,4500],  "36059":[2000,2600,3200,4500,6500],
    "36103":[2200,2900,3800,5500,8000],  "36119":[2300,3000,3900,5500,7500],
    "36071":[1200,1500,1900,2700,3800],  "36087":[1400,1800,2300,3200,4500],
    "34003":[1500,1900,2400,3200,4500],  "34013":[1600,2000,2500,3300,4500],
    "34017":[1400,1750,2200,3000,4200],  "34031":[1300,1600,2000,2700,3800],
    "34039":[1400,1750,2200,3000,4200],  "34023":[1300,1600,2000,2800,4000],
    "34025":[1200,1500,1900,2600,3700],  "34029":[1100,1400,1800,2500,3500],
    "34007":[1000,1300,1650,2300,3200],  "34005":[1100,1400,1800,2500,3500],
    "34027":[1400,1750,2200,3100,4400],  "34035":[1500,1850,2350,3300,4600],
    "06037":[2200,2800,3800,5500,7500],  "06073":[2000,2600,3400,4800,6800],
    "06085":[2800,3500,4500,6500,9000],  "06001":[2500,3200,4200,6000,8500],
    "06075":[3000,3800,5000,7000,9500],  "06059":[2000,2600,3400,4800,6800],
    "06065":[1500,1900,2500,3500,5000],  "06071":[1300,1650,2100,3000,4200],
    "06013":[2300,2900,3800,5400,7700],  "06081":[2800,3600,4700,6700,9500],
    "48201":[1100,1400,1800,2500,3500],  "48113":[1200,1500,2000,2800,4000],
    "48453":[1300,1600,2100,3000,4200],  "48029":[1000,1300,1700,2400,3400],
    "48439":[1200,1550,2050,2900,4100],  "48121":[1300,1650,2150,3000,4300],
    "48085":[1400,1750,2300,3200,4500],  "48157":[1100,1400,1850,2600,3700],
    "12086":[2000,2600,3400,4800,7000],  "12011":[1800,2300,3000,4200,6000],
    "12095":[1600,2000,2700,3700,5200],  "12057":[1500,1900,2500,3500,4900],
    "12099":[1700,2200,2900,4100,5800],  "12009":[1400,1800,2300,3300,4700],
    "12031":[1300,1650,2100,3000,4200],  "17031":[1600,2000,2600,3800,5500],
    "17043":[1300,1650,2100,3000,4200],  "17197":[1100,1400,1800,2500,3500],
    "17097":[1200,1500,1950,2700,3800],  "25025":[2500,3200,4200,5800,8000],
    "25017":[2000,2600,3400,4800,6800],  "25021":[1800,2300,3000,4300,6100],
    "25023":[1500,1900,2500,3500,5000],  "53033":[1900,2400,3200,4500,6500],
    "53061":[1600,2000,2700,3800,5400],  "53053":[1500,1900,2500,3500,5000],
    "13121":[1500,1900,2500,3500,5000],  "13067":[1400,1750,2300,3200,4500],
    "13089":[1300,1650,2150,3000,4300],  "13135":[1200,1550,2000,2800,4000],
    "42101":[1400,1800,2300,3200,4500],  "42091":[1600,2100,2800,3900,5500],
    "42017":[1500,1900,2500,3500,5000],  "42045":[1400,1750,2300,3200,4500],
    "42003":[1200,1550,2000,2800,4000],  "08031":[1800,2200,2900,4100,5800],
    "08059":[1700,2100,2800,3900,5500],  "08005":[1800,2200,2950,4100,5800],
    "08035":[1900,2400,3200,4500,6300],  "04013":[1300,1600,2100,3000,4200],
    "04019":[1100,1400,1800,2600,3700],  "32003":[1400,1750,2300,3200,4500],
    "32031":[1500,1900,2500,3500,4900],  "41051":[1600,2000,2700,3800,5400],
    "41067":[1400,1750,2300,3200,4500],  "26163":[1200,1550,2000,2800,4000],
    "26125":[1300,1650,2100,3000,4200],  "27053":[1400,1750,2300,3200,4500],
    "27123":[1300,1650,2150,3000,4200],  "37119":[1300,1650,2100,3000,4200],
    "37183":[1400,1750,2300,3200,4500],  "51059":[1800,2300,3000,4300,6000],
    "51013":[1700,2150,2800,4000,5700],  "24031":[1600,2000,2700,3800,5400],
    "24033":[1500,1900,2500,3500,5000],  "24005":[1600,2000,2700,3800,5400],
    "24510":[1400,1800,2400,3400,4800],  "39049":[1000,1250,1650,2300,3300],
    "39035":[900,1150,1500,2100,3000],   "39061":[1000,1250,1650,2300,3200],
    "47037":[1400,1750,2300,3200,4500],  "47157":[1200,1550,2000,2800,4000],
    "29189":[1100,1400,1850,2600,3700],  "29095":[1000,1300,1700,2400,3400],
}
STATE_RENT_FALLBACK = {
    "34":[1300,1650,2100,2900,4100],"36":[2000,2600,3500,5000,7500],
    "06":[1800,2300,3100,4500,6500],"48":[1000,1250,1650,2300,3300],
    "12":[1400,1800,2400,3400,4800],"25":[1800,2300,3100,4400,6200],
    "17":[1200,1500,2000,2800,4000],"39":[900,1150,1500,2100,3000],
    "42":[1100,1400,1850,2600,3700],"53":[1600,2000,2700,3800,5500],
    "08":[1400,1750,2300,3200,4500],"04":[1100,1400,1850,2600,3700],
    "13":[1200,1500,2000,2800,4000],"37":[1100,1400,1850,2600,3700],
    "51":[1400,1800,2400,3400,4800],"24":[1400,1800,2400,3400,4800],
    "47":[1100,1400,1850,2600,3700],"26":[1000,1250,1650,2300,3300],
    "27":[1100,1400,1850,2600,3700],"32":[1200,1500,2000,2800,4000],
    "41":[1300,1650,2150,3000,4300],"29":[900,1150,1500,2100,3000],
}
STATE_TAX_FALLBACK = {
    "34":0.0220,"36":0.0172,"06":0.0075,"48":0.0160,"12":0.0083,
    "25":0.0118,"17":0.0205,"39":0.0153,"42":0.0153,"26":0.0142,
    "53":0.0093,"08":0.0051,"04":0.0063,"13":0.0092,"37":0.0084,
    "51":0.0080,"24":0.0099,"47":0.0068,"27":0.0111,"32":0.0060,
    "41":0.0097,"29":0.0099,
}

# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────
def get_counties(state_abbr):
    state_fips = STATE_FIPS[state_abbr]
    url  = f"https://api.census.gov/data/2020/dec/pl?get=NAME&for=county:*&in=state:{state_fips}"
    r    = requests.get(url, timeout=15)
    data = r.json()
    counties = []
    for row in data[1:]:
        county_name = row[0].split(",")[0].strip()
        county_fips = row[2]
        counties.append({"name": county_name, "fips": county_fips})
    return sorted(counties, key=lambda x: x["name"])

def get_home_price(county_name, state_abbr, county_fips):
    fips_key     = str(STATE_FIPS.get(state_abbr.upper(),"00")).zfill(2) + str(county_fips).zfill(3)
    full_state   = STATE_NAMES.get(state_abbr.upper(), state_abbr)
    county_clean = (county_name.lower()
                    .replace(" county","").replace(" parish","")
                    .replace(" borough","").replace(" census area","").strip())
    try:
        url = ("https://files.zillowstatic.com/research/public_csvs/zhvi/"
               "County_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv")
        df        = pd.read_csv(url)
        date_cols = [c for c in df.columns if re.match(r"\d{4}-\d{2}-\d{2}", c)]
        result    = pd.DataFrame()
        mask = (df["StateName"].str.strip().str.lower() == full_state.lower()) & \
               (df["RegionName"].str.strip().str.lower().str.contains(county_clean, regex=False))
        result = df[mask]
        if result.empty and "StateCodeFIPS" in df.columns:
            sfn   = int(STATE_FIPS.get(state_abbr.upper(), "0"))
            mask2 = (df["StateCodeFIPS"] == sfn) & \
                    (df["RegionName"].str.strip().str.lower().str.contains(county_clean, regex=False))
            result = df[mask2]
        if result.empty:
            mask3  = (df["StateName"].str.strip().str.lower() == full_state.lower()) & \
                     (df["RegionName"].str.strip().str.lower().str.startswith(county_clean[:5]))
            result = df[mask3]
        if not result.empty:
            price_now = float(result[date_cols[-1]].values[0])
            if len(date_cols) >= 61:
                price_5yr = float(result[date_cols[-61]].values[0])
                cagr = (price_now / price_5yr) ** (1/5) - 1
            else:
                cagr = STATE_APPRECIATION.get(STATE_FIPS.get(state_abbr.upper(),"00"), 0.04)
            if cagr < 0:
                override = COUNTY_PRICES.get(fips_key)
                cagr = override[1] if override else max(
                    STATE_APPRECIATION.get(STATE_FIPS.get(state_abbr.upper(),"00"), 0.04), 0.02)
            return round(price_now), round(cagr, 4)
    except:
        pass
    if fips_key in COUNTY_PRICES:
        return COUNTY_PRICES[fips_key]
    return 350000, STATE_APPRECIATION.get(STATE_FIPS.get(state_abbr.upper(),"00"), 0.04)

def get_rent(state_fips, county_fips, bedrooms):
    fips_key = str(state_fips).zfill(2) + str(county_fips).zfill(3)
    rents    = MARKET_RENTS.get(fips_key)
    if rents:
        return rents[min(bedrooms, 4)]
    fallback = STATE_RENT_FALLBACK.get(state_fips, [900,1150,1550,2200,3100])
    return fallback[min(bedrooms, 4)]

def get_tax_rate(state_fips, county_fips):
    url = (f"https://api.census.gov/data/2022/acs/acs5"
           f"?get=B25103_001E,B25077_001E"
           f"&for=county:{county_fips}&in=state:{state_fips}")
    try:
        r    = requests.get(url, timeout=15)
        data = r.json()
        annual_tax = float(data[1][0])
        home_value = float(data[1][1])
        if home_value > 0 and annual_tax > 0:
            return round(annual_tax / home_value, 4)
    except:
        pass
    return STATE_TAX_FALLBACK.get(state_fips, 0.0120)

def run_simulation(home_price, monthly_rent, tax_rate, appreciation,
                   down_pct, mortgage_rate, loan_term_years,
                   investment_return, years,
                   annual_rent_increase=0.03,
                   maintenance_rate=0.01, insurance_annual=1800):

    down_payment   = home_price * down_pct
    loan_amount    = home_price - down_payment
    monthly_rate_m = mortgage_rate / 12
    total_payments = loan_term_years * 12

    if mortgage_rate > 0:
        monthly_mortgage = loan_amount * (monthly_rate_m * (1 + monthly_rate_m)**total_payments) / \
                           ((1 + monthly_rate_m)**total_payments - 1)
    else:
        monthly_mortgage = loan_amount / total_payments

    monthly_tax         = (home_price * tax_rate) / 12
    monthly_maintenance = (home_price * maintenance_rate) / 12
    monthly_insurance   = insurance_annual / 12
    total_monthly_buy   = monthly_mortgage + monthly_tax + monthly_maintenance + monthly_insurance

    rows          = []
    home_value    = home_price
    loan_balance  = loan_amount
    invest_port   = down_payment
    buy_invest    = 0.0
    cur_rent      = monthly_rent
    cum_buy_cost  = down_payment
    cum_rent_cost = 0

    for yr in range(1, years + 1):
        home_value *= (1 + appreciation)
        for _ in range(12):
            interest     = loan_balance * monthly_rate_m
            principal    = monthly_mortgage - interest
            loan_balance = max(loan_balance - principal, 0)
        equity = home_value - loan_balance
        cum_buy_cost += total_monthly_buy * 12

        buy_monthly_saving = max(cur_rent - total_monthly_buy, 0)
        buy_invest *= (1 + investment_return)
        for _ in range(12):
            buy_invest += buy_monthly_saving * (1 + investment_return / 12)

        total_buy_wealth = equity + buy_invest
        net_buy_cost     = cum_buy_cost - home_value

        rent_monthly_saving = max(total_monthly_buy - cur_rent, 0)
        invest_port *= (1 + investment_return)
        for _ in range(12):
            invest_port += rent_monthly_saving * (1 + investment_return / 12)
        cum_rent_cost += cur_rent * 12

        rows.append({
            "year": yr,
            "home_value": round(home_value),
            "loan_balance": round(loan_balance),
            "equity": round(equity),
            "buy_invest": round(buy_invest),
            "total_buy_wealth": round(total_buy_wealth),
            "rent_portfolio": round(invest_port),
            "monthly_rent": round(cur_rent),
            "cum_buy_paid": round(cum_buy_cost),
            "cum_rent_paid": round(cum_rent_cost),
            "net_buy_loss": round(net_buy_cost),
            "net_rent_loss": round(cum_rent_cost),
            "winner": "Buy" if total_buy_wealth > invest_port else "Rent",
        })
        cur_rent *= (1 + annual_rent_increase)

    breakeven_yr = next((r["year"] for r in rows if r["total_buy_wealth"] >= r["rent_portfolio"]), None)
    final = rows[-1]

    return {
        "rows": rows,
        "monthly_mortgage": round(monthly_mortgage),
        "monthly_tax": round(monthly_tax),
        "monthly_maintenance": round(monthly_maintenance),
        "monthly_insurance": round(monthly_insurance),
        "total_monthly_buy": round(total_monthly_buy),
        "down_payment": round(down_payment),
        "loan_amount": round(loan_amount),
        "final_buy_wealth": final["total_buy_wealth"],
        "final_rent_portfolio": final["rent_portfolio"],
        "final_home_value": final["home_value"],
        "final_cum_buy": final["cum_buy_paid"],
        "final_cum_rent": final["cum_rent_paid"],
        "final_net_buy_loss": final["net_buy_loss"],
        "breakeven_yr": breakeven_yr,
        "wealth_winner": "Buying" if final["total_buy_wealth"] > final["rent_portfolio"] else "Renting",
        "cost_winner": "Buying" if final["net_buy_loss"] < final["cum_rent_paid"] else "Renting",
    }

def build_charts(rows, monthly_mortgage, monthly_tax,
                 monthly_maintenance, monthly_insurance,
                 monthly_rent, country="US"):
    years_list = [r["year"] for r in rows]
    buy_w   = [r["total_buy_wealth"]  for r in rows]
    rent_w  = [r["rent_portfolio"]    for r in rows]
    net_buy = [r["net_buy_loss"]      for r in rows]
    net_rnt = [r["net_rent_loss"]     for r in rows]

    div = 100000 if country == "India" else 1000
    lbl = "Lakhs" if country == "India" else "$k"
    sym = "₹" if country == "India" else "$"

    fig = make_subplots(rows=2, cols=2,
        subplot_titles=[
            f"Total Wealth: Buy vs Rent ({lbl})",
            f"Monthly Costs ({sym})",
            f"True Money Lost Forever ({lbl})",
            f"Buyer Wealth Advantage ({lbl})"
        ],
        vertical_spacing=0.18, horizontal_spacing=0.12)

    fig.add_trace(go.Scatter(x=years_list, y=[w/div for w in buy_w],
        name="Buy Wealth", line=dict(width=3, color="#3B82F6")), row=1, col=1)
    fig.add_trace(go.Scatter(x=years_list, y=[w/div for w in rent_w],
        name="Rent Portfolio", line=dict(width=3, color="#F97316", dash="dash")), row=1, col=1)

    fig.add_trace(go.Bar(
        x=["Mortgage","Tax","Maint.","Insurance","Rent"],
        y=[monthly_mortgage, monthly_tax, monthly_maintenance, monthly_insurance, monthly_rent],
        marker_color=["#3B82F6","#60A5FA","#93C5FD","#BFDBFE","#F97316"],
        showlegend=False), row=1, col=2)

    fig.add_trace(go.Scatter(x=years_list, y=[v/div for v in net_buy],
        name="Buyer True Loss", line=dict(width=2, color="#22C55E")), row=2, col=1)
    fig.add_trace(go.Scatter(x=years_list, y=[v/div for v in net_rnt],
        name="Renter True Loss", line=dict(width=2, color="#EF4444", dash="dash")), row=2, col=1)

    net_adv = [(buy_w[i] - rent_w[i]) / div for i in range(len(rows))]
    colors  = ["#22C55E" if v >= 0 else "#EF4444" for v in net_adv]
    fig.add_trace(go.Bar(x=years_list, y=net_adv,
        marker_color=colors, showlegend=False), row=2, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color="#6B7280", row=2, col=2)

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1F2937"),
        height=700,
        showlegend=True,
        legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        margin=dict(t=80, b=40, l=40, r=40),
    )
    for r, c in [(1,1),(2,1),(2,2)]:
        fig.update_xaxes(title_text="Year", gridcolor="#E5E7EB", row=r, col=c)
    fig.update_yaxes(title_text=f"({lbl})", gridcolor="#E5E7EB", row=1, col=1)
    fig.update_yaxes(title_text=f"{sym}/mo",  gridcolor="#E5E7EB", row=1, col=2)
    fig.update_yaxes(title_text=f"({lbl})", gridcolor="#E5E7EB", row=2, col=1)
    fig.update_yaxes(title_text=f"({lbl})", gridcolor="#E5E7EB", row=2, col=2)
    fig.update_xaxes(gridcolor="#E5E7EB", row=1, col=2)

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    states_list = [{"abbr": k, "name": v} for k, v in sorted(STATE_NAMES.items(), key=lambda x: x[1])]
    india_states = sorted(INDIA_STATES_DATA.keys())
    return render_template("index.html",
                           us_states=states_list,
                           india_states=india_states,
                           india_states_data=INDIA_STATES_DATA,
                           india_city_data=INDIA_CITY_DATA)

@app.route("/api/counties/<state_abbr>")
def api_counties(state_abbr):
    try:
        counties = get_counties(state_abbr.upper())
        return jsonify(counties)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/india_cities/<state_name>")
def api_india_cities(state_name):
    cities = INDIA_STATES_DATA.get(state_name, [])
    result = []
    for city in cities:
        d = INDIA_CITY_DATA.get(city, {})
        result.append({
            "name": city,
            "price": d.get("price", 0),
            "rent": d.get("rent", 0),
            "appr": d.get("appr", 0),
            "tax": d.get("tax", 0),
        })
    return jsonify(result)

@app.route("/calculate", methods=["POST"])
def calculate():
    try:
        f       = request.form
        country = f.get("country", "US")

        if country == "India":
            city         = f.get("india_city")
            state_name   = f.get("india_state")
            d            = INDIA_CITY_DATA.get(city, {})
            home_price   = float(f.get("home_price_override") or d["price"])
            monthly_rent = float(f.get("rent_override") or d["rent"])
            tax_rate     = d.get("tax", 0.002)
            appreciation = d.get("appr", 0.07)
            location     = f"{city}, {state_name}"
            currency     = "INR"
            sym          = "₹"
            rent_inc     = 0.05
            maint        = 0.005
            insurance    = 8000
        else:
            state_abbr   = f.get("us_state")
            county_name  = f.get("county_name")
            county_fips  = f.get("county_fips")
            state_fips   = STATE_FIPS.get(state_abbr.upper(), "00")
            bedrooms     = int(f.get("bedrooms", 2))
            home_price, appreciation = get_home_price(county_name, state_abbr, county_fips)
            monthly_rent = get_rent(state_fips, county_fips, bedrooms)
            tax_rate     = get_tax_rate(state_fips, county_fips)
            location     = f"{county_name}, {state_abbr.upper()}"
            currency     = "USD"
            sym          = "$"
            rent_inc     = 0.03
            maint        = 0.01
            insurance    = 1800

        down_pct        = float(f.get("down_pct", 20)) / 100
        mortgage_rate   = float(f.get("mortgage_rate", 7)) / 100
        loan_term       = int(f.get("loan_term", 30))
        inv_return      = float(f.get("inv_return", 8)) / 100
        years           = int(f.get("years", 15))

        sim = run_simulation(
            home_price, monthly_rent, tax_rate, appreciation,
            down_pct, mortgage_rate, loan_term, inv_return, years,
            annual_rent_increase=rent_inc,
            maintenance_rate=maint,
            insurance_annual=insurance,
        )

        chart_json = build_charts(
            sim["rows"],
            sim["monthly_mortgage"], sim["monthly_tax"],
            sim["monthly_maintenance"], sim["monthly_insurance"],
            monthly_rent, country=country
        )

        return render_template("results.html",
            location=location, country=country, sym=sym,
            home_price=home_price, monthly_rent=monthly_rent,
            tax_rate=tax_rate, appreciation=appreciation,
            down_pct=down_pct, mortgage_rate=mortgage_rate,
            loan_term=loan_term, inv_return=inv_return, years=years,
            sim=sim, chart_json=chart_json,
        )
    except Exception as e:
        return f"<h2>Error: {e}</h2><a href='/'>Go Back</a>", 500

if __name__ == "__main__":
    app.run(debug=True)