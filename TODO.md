add methods for institutional holdings:

for a given 13-f filer, what is the change in portfolio weight for a given ticker

TOP_13F_FILERS = [
    "0001067983",  # Berkshire Hathaway
    "0001336528",  # Pershing Square Capital Management
    "0001649339",  # Scion Asset Management
    "0001350694",  # Bridgewater Associates
    "0001006438",  # Appaloosa Management
    "0001040273",  # Third Point
    "0001167483",  # Tiger Global Management
    "0001456346",  # Coatue Management
    "0001536414",  # Duquesne Family Office
    "0001029160",  # Soros Fund Management
    "0001079114",  # Greenlight Capital
    "0001037389",  # Renaissance Technologies
    "0001009207",  # D. E. Shaw
    "0001179392",  # Two Sigma Investments
    "0001423053",  # Citadel Advisors
    "0001273087",  # Millennium Management
    "0001603466",  # Point72 Asset Management
    "0001103804",  # Viking Global Investors
    "0001061165",  # Lone Pine Capital
    "0001061768",  # Baupost Group
]

# Edge cases:

# 0001336528 had an amendment in 2024-12-31, check that this is accounted for
# amendments that are not additive but RESTATE, we need to check the primary_doc.xml and see the "amendmentType", either "RESTATEMENT" OR "NEW HOLDINGS"




# For fundamentals:

Look at MicroStrategy in 2000/Enron in 2001, BEST EXAMPLE IS CLVT IN 2020-12-31
https://www.sec.gov/ix?doc=/Archives/edgar/data/0001764046/000176404621000022/clvt-20201231.htm - PAGE 33
https://www.sec.gov/ix?doc=/Archives/edgar/data/1764046/000176404622000027/clvt-20201231.htm - PAGE 43

I NEED TO ADD MULTIPLE TIME PERIODS TO THE PARQUET - 2025/2020/2015/2010/2009/2008 - DONE

Take MSFT - 2018-06-30, the tags for certain things changed (like cost of revenue), so normalising
periods doesnt work as it is done on the concept rather than the normalised tag, but can't do on normalsied tag
either as multiple things can map to one tag so its not a one-to-one mapping, instead what we need to do
is to MAP the old concepts to the new concepts

ALSO we need to implement an as_of_date, e.g. for AMZN, interest expense for 2009-12-31 is only reported in the
2011-12-31, so the is_primary_period flag removes it, but we should really make a flag that is (is_before_as_of_date)
so we can then get the LATEST information for all periods
