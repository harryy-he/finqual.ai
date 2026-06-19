1) the engine.process is removing filed information and keeping only one set of end values, so its losing any revision values (see CLVT)

2) need to look at the calculation linkbase for custom tags (e.g. 2020-12-31 CLVT linkbase for cost of revenues is 
"clvt_CostOfRevenuesExcludingDepreciationAndAmortization")

3) get_income_statement(
    ticker: str,
    as_of_date: date | None = None,      # PIT cutoff on known_date; None = today
    start_period: date | None = None,    # period_date lower bound
    end_period: date | None = None,      # period_date upper bound
    include_revisions: bool = False,     # False = collapse to latest-known-per-period; True = every revision
)

so every single dataset should have identifier, metric, as_of_date, reference_date, revision_number

4) make sure all methods return the format that will go into SQL. a separate transformer class (the API) will set above this

5) some companies do not report gross profit or cost of revenue (e.g. AMZN or CLVT), so we just set both to 0 if both are nan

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

look at **https://xbrl.fasb.org/us-gaap/**

ALSO we need to implement an as_of_date, e.g. for AMZN, interest expense for 2009-12-31 is only reported in the
2011-12-31, so the is_primary_period flag removes it, but we should really make a flag that is (is_before_as_of_date)
so we can then get the LATEST information for all periods OR we do not filter out items that are not in primary_period and then
we can aggregate for each filing 

change/implement a method that aggregates based on information for each end period given an as_of_date rather than per filing

The four files you need, all under /us-gaap/2025/elts/
1. Concept-to-label mapping
https://xbrl.fasb.org/us-gaap/2025/elts/us-gaap-lab-2025.xml
This is the label linkbase. It maps every concept code to its human-readable label, including standard labels, documentation strings, deprecated labels, and deprecation dates. This is where you find CostOfGoodsAndServicesSold → "Cost of Goods and Services Sold" and importantly the deprecatedLabel entries that tell you when a concept was retired and what it was called before.
2. Parent-child calculation relationships
https://xbrl.fasb.org/us-gaap/2025/elts/us-gaap-cal-2025.xml
This is the calculation linkbase. It defines the arithmetic parent-child tree — every concept's children that sum to it, with weights (+1 or -1 for debits/credits). This is what your NodeTree is already built from. The income statement tree 124000 and balance sheet tree 104000 are in here.
3. Deprecation and concept rename mapping
https://xbrl.fasb.org/us-gaap/2025/elts/us-gaap-dep-2025.xml
This is the deprecation linkbase — the file you specifically need for the MSFT concept rename problem. It contains entries like:
xml<link:label xlink:label="CostOfRevenue_dep" 
            xlink:role="http://xbrl.org/2009/role/deprecatedLabel">
    Deprecated in favour of CostOfGoodsAndServicesSold
</link:label>
4. Definition/hierarchy relationships
https://xbrl.fasb.org/us-gaap/2025/elts/us-gaap-def-2025.xml
Dimensional relationships — less relevant for your use case but useful for segment reporting.

1) NEED TO MAP THE YF LABELS TO THE EDGAR LABELS IN LABEL_CONSOLIDATION
