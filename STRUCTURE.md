The structure of the package is as follows:

1st level: data ingestion in the form of Provider classes for each data source,
the key for this is that each Provider class has a fetch_vintages method and a
fetch_metadata method

2nd level: a generic timeseriesengine that operates on a normalised event stream
filtered by (provider, metric)

3rd level: a domain specific engine to extend timeseriesengine for any other classes,
i.e. sec 10-k adds a get_statement() method 

4th level: a domain wrapper for all the different types of engines so we can 
access like finqualai.fundamentals.get_statement() or finqualai.economics.get_series("gdp")