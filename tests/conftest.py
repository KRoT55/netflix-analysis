import pandas as pd
import pytest


@pytest.fixture
def raw():
    """Small catalog with the real file's quirks (tests only)."""
    rows = [
        ("s1", "Movie", "Space Wars", "Ann Lee", "Bo Diaz, Cy Ng", "United States", "September 9, 2019", 2018, "PG-13", "120 min", "Action & Adventure, Sci-Fi & Fantasy", "Rebels fight an empire across the galaxy with starships."),
        ("s2", "Movie", "Space Wars II", "Ann Lee", "Bo Diaz", "United States", " January 1, 2020", 2019, "PG-13", "130 min", "Action & Adventure, Sci-Fi & Fantasy", "The rebels return to fight the empire in a galaxy war with starships."),
        ("s3", "TV Show", "Cook Off", None, "Di Fox", "India, United Kingdom", "March 3, 2021", 2021, "TV-PG", "2 Seasons", "Reality TV", "Home cooks compete in a kitchen cooking contest."),
        ("s4", "TV Show", "Bake Off", None, "Di Fox, Ed Ma", "United Kingdom", "April 4, 2021", 2021, "TV-PG", "1 Season", "Reality TV", "Bakers compete in a kitchen baking contest."),
        ("s5", "Movie", "Comic Hour", "Gus Ro", None, None, "May 5, 2017", 2017, "74 min", None, "Stand-Up Comedy", "A comedian jokes about life on stage."),
        ("s6", "Movie", "Comic Night", "Gus Ro", None, "United States", None, 2016, "TV-MA", "66 min", "Stand-Up Comedy", "A comedian jokes on stage about family life."),
    ]
    cols = ["show_id", "type", "title", "director", "cast", "country", "date_added", "release_year",
            "rating", "duration", "listed_in", "description"]
    return pd.DataFrame(rows, columns=cols)
