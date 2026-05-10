we can refactor most of the methods in seriesengine to use get_event_release
as the main backbone (for things like stats and growth we need the full history
to calculate the stats so we can buffer the start_date to be before the user
input start_date)