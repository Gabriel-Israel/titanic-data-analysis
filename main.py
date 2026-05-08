import numpy as np
import pandas as pd

# Read titanic dataset into the workspace
data = pd.read_csv("titanic.csv")
data_set = pd.DataFrame(data)


# Data Exploration Function
def data_exploration(df):
    """
    Performs comprehensive exploration of the Titanic dataset.
    
    Args:
        df (pd.DataFrame): The raw DataFrame from CSV.
    
    Returns:
        dict: Contains exploration results (shape, dtypes, null counts, descriptive stats).
    """
    print("\n             DATA EXPLORATION")
    
    # Display dataset shape
    data_shape = df.shape
    print(f"Dataset shape: {data_shape[0]} rows, {data_shape[1]} columns")
    
    # Display first few rows
    print("\nFirst 5 rows:")
    print(df.head())
    
    # Display last few rows
    print("\nLast 5 rows:")
    print(df.tail())
    
    # Display data types
    print("\nData types:")
    data_types = df.dtypes
    print(data_types)
    
    # Display null values for all columns
    print("\nNull values per column:")
    null_counts = df.isnull().sum()
    print(null_counts)
    
    # Display percentage of null values
    print("\nPercentage of null values:")
    null_percentage = (df.isnull().sum() / len(df)) * 100
    print(null_percentage.round(2))
    
    # Display basic descriptive statistics
    print("\nDescriptive statistics:")
    descriptive_stats = df.describe()
    print(descriptive_stats)
    
    # # Display unique values for categorical columns
    # print("\nUnique values in categorical columns:")
    # categorical_cols = df.select_dtypes(include=['object']).columns
    # for col in categorical_cols:
    #     unique_count = df[col].nunique()
    #     print(f"  {col}: {unique_count} unique values")
    
    # Summary insights
    print("\nExploration Summary:")
    total_nulls = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    null_percentage_total = (total_nulls / total_cells) * 100
    print(f"  Total null values: {total_nulls} ({round(null_percentage_total, 2)}%)")
    print(f"  Total columns: {df.shape[1]}")
    print(f"  Total rows: {df.shape[0]}\n")
    
    return {
        "shape": data_shape,
        "dtypes": data_types,
        "null_counts": null_counts,
        "null_percentage": null_percentage,
        "descriptive_stats": descriptive_stats,
    }


# Apply data exploration
exploration_results = data_exploration(data_set)


# Data Cleaning
# Data Cleaning Function

def clean_data(df):
    """
    Cleans the Titanic dataset by dropping irrelevant columns, filling missing values,
    and converting data types for clarity.

    Args:
        df (pd.DataFrame): The raw DataFrame from CSV.

    Returns:
        pd.DataFrame: The cleaned DataFrame.
    """
    # Drop 'Cabin' column due to high null values (modifies in place for efficiency)
    df.drop(columns=["Cabin"], inplace=True)

    # Fill missing 'Age' values with the mean and round to 2 decimals
    df["Age"] = df["Age"].fillna(df["Age"].mean()).round(2)

    # Replace 'Survived' values with booleans for clarity
    df["Survived"] = df["Survived"].replace({1: True, 0: False})

    # Check for any remaining nulls (optional, for debugging)
    # print(df.isnull().sum())
    df.to_csv("cleaned_titanic.csv", index=False)  # Save cleaned data to a new CSV file
    return df




# Apply cleaning to the loaded data
new_data_set = clean_data(data_set)


# Data insights
# 1 Overall analysis
# How many people survived?

def overall_analysis(df):
    """
    Performs overall survival analysis on the Titanic dataset.
    
    Args:
        df (pd.DataFrame): The cleaned DataFrame.
    
    Returns:
        tuple: (total_passengers, total_survivors, total_perished, survival_rate)
    """
    # Store total numbers of passengers
    total_passengers = df["PassengerId"].count()
    
    # Re-creates a DataFrame for only survived and unsurvived passengers
    survived_passengers = df[df["Survived"] == True]
    perished_passengers = df[df["Survived"] == False]
    
    # Counts the total numbers of passengers that survived and those that didn't
    total_survivors = survived_passengers["Survived"].count()
    total_perished_passengers = perished_passengers["Survived"].count()
    
    # Calculate survival rate
    survival_rate = (total_survivors / total_passengers) * 100
    
    # Print results for visibility
    print(f"Total passengers: {total_passengers}")
    print(f"Total survivors: {total_survivors}")
    print(f"Total perished: {total_perished_passengers}")
    print(f"Survival rate: {round(survival_rate, 2)}%\n")
    
    return total_passengers, total_survivors, total_perished_passengers, survival_rate
# Apply overall analysis
print("             OVERALL ANALYSES")
total_passengers, total_survivors, total_perished_passengers, survival_rate = overall_analysis(new_data_set)

# 2. Gender Analysis
# Who survived more: male or female?

def gender_analysis(df, total_survivors):
    """
    Analyzes survival rates by gender among survivors.
    
    Args:
        df (pd.DataFrame): The cleaned DataFrame.
        total_survivors (int): Total number of survivors from overall analysis.
    
    Returns:
        tuple: (total_males_survived, total_females_survived, male_survival_rate, female_survival_rate)
    """
    # Re-create a DataFrame where the survived passengers were males
    survived_male = df[(df["Survived"] == True) & (df["Sex"] == "male")]
    
    # Count the total survived males
    total_males_survived = survived_male["Sex"].count()
    
    # Count the total survived females
    total_females_survived = total_survivors - total_males_survived
    
    # Calculate survival rates based on Sex (among survivors)
    male_survival_rate = (total_males_survived / total_survivors) * 100
    female_survival_rate = (total_females_survived / total_survivors) * 100
    
    # Print results for visibility
    print(f"Total males survived: {total_males_survived}")
    print(f"Total females survived: {total_females_survived}")
    print(f"Male survival rate among survivors: {round(male_survival_rate, 2)}%")
    print(f"Female survival rate among survivors: {round(female_survival_rate, 2)}%\n")
    
    return total_males_survived, total_females_survived, male_survival_rate, female_survival_rate

# Apply gender analysis
print("             GENDER ANALYSIS")
total_males_survived, total_females_survived, male_survival_rate, female_survival_rate = gender_analysis(new_data_set, total_survivors)


# 3. Class Analysis
# Did passenger class affect survival?

def class_analysis(df, total_survivors):
    """
    Analyzes survival rates by passenger class (1st, 2nd, 3rd) among survivors.
    
    Args:
        df (pd.DataFrame): The cleaned DataFrame.
        total_survivors (int): Total number of survivors from overall analysis.
    
    Returns:
        tuple: (first_class_survivals, second_class_survivals, third_class_survivals, 
                first_class_survival_rate, second_class_survival_rate, third_class_survival_rate)
    """
    # Re-create DataFrames for survived passengers by class
    survived_1st_class_data_set = df[(df['Pclass'] == 1) & (df["Survived"] == True)]
    survived_2nd_class_data_set = df[(df['Pclass'] == 2) & (df["Survived"] == True)]
    survived_3rd_class_data_set = df[(df['Pclass'] == 3) & (df["Survived"] == True)]
    
    # Count survivors by class
    first_class_survivals = survived_1st_class_data_set["Pclass"].count()
    second_class_survivals = survived_2nd_class_data_set["Pclass"].count()
    third_class_survivals = survived_3rd_class_data_set["Pclass"].count()
    
    # Calculate survival rates by class (among survivors)
    first_class_survival_rate = (first_class_survivals / total_survivors) * 100
    second_class_survival_rate = (second_class_survivals / total_survivors) * 100
    third_class_survival_rate = (third_class_survivals / total_survivors) * 100
    
    # Print results for visibility
    print(f"1st class survivors: {first_class_survivals}")
    print(f"2nd class survivors: {second_class_survivals}")
    print(f"3rd class survivors: {third_class_survivals}")
    print(f"1st class survival rate among survivors: {round(first_class_survival_rate, 2)}%")
    print(f"2nd class survival rate among survivors: {round(second_class_survival_rate, 2)}%")
    print(f"3rd class survival rate among survivors: {round(third_class_survival_rate, 2)}%\n")
    
    return first_class_survivals, second_class_survivals, third_class_survivals, \
           first_class_survival_rate, second_class_survival_rate, third_class_survival_rate

# Apply class analysis
print("             CLASS ANALYSIS")
first_class_survivals, second_class_survivals, third_class_survivals, \
first_class_survival_rate, second_class_survival_rate, third_class_survival_rate = class_analysis(new_data_set, total_survivors)


# 4. Age Analysis
# Did age affect survival?

def age_analysis(df):
    """
    Analyzes the relationship between age and survival.
    
    Args:
        df (pd.DataFrame): The cleaned DataFrame.
    
    Returns:
        tuple: (avg_age_survivors, avg_age_perished, age_difference)
    """
    # Re-create DataFrames for survived and perished passengers with valid ages
    age_of_survivors = df[df["Survived"] == True]
    age_of_perished = df[df["Survived"] == False]
    
    # Calculate average age for survivors and perished
    avg_age_survivors = age_of_survivors["Age"].mean()
    avg_age_perished = age_of_perished["Age"].mean()
    
    # Calculate age difference (survivors vs. perished)
    age_difference = avg_age_perished - avg_age_survivors
    
    # Print results for visibility
    print(f"Average age of survivors: {round(avg_age_survivors, 2)}")
    print(f"Average age of perished: {round(avg_age_perished, 2)}")
    print(f"Age difference (perished - survivors): {round(age_difference, 2)}\n")
    
    return avg_age_survivors, avg_age_perished, age_difference

# Apply age analysis
print("             AGE ANALYSIS")
avg_age_survivors, avg_age_perished, age_difference = age_analysis(new_data_set)


# 5. Family Size Analysis
# Does family size affect survival?

def family_size_analysis(df, total_survivors):
    """
    Analyzes survival rates by family size.
    
    Args:
        df (pd.DataFrame): The cleaned DataFrame.
        total_survivors (int): Total number of survivors from overall analysis.
    
    Returns:
        tuple: (family_size_counts, alone_survivors, family_survivors, 
                alone_survival_rate, family_survival_rate)
    """
    # Create FamilySize column (SibSp + Parch + 1)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    
    # Get unique family sizes and sort for clarity
    unique_family_sizes = sorted(df["FamilySize"].unique())
    
    # Count survivors by family size using a loop
    family_size_counts = {}
    for family_size in unique_family_sizes:
        survivors_in_size = df[(df["FamilySize"] == family_size) & (df["Survived"] == True)]
        count = survivors_in_size["FamilySize"].count()
        family_size_counts[family_size] = count
    
    # Print survivors by family size for visibility
    print("Survivors by Family Size:")
    for family_size, count in family_size_counts.items():
        print(f"  Family Size {family_size}: {count} survivors")
    
    # Separate alone (FamilySize = 1) vs. with family (FamilySize > 1)
    alone_survivors = family_size_counts.get(1, 0)
    family_survivors = sum([count for size, count in family_size_counts.items() if size > 1])
    
    # Calculate survival rates
    alone_survival_rate = (alone_survivors / total_survivors) * 100
    family_survival_rate = (family_survivors / total_survivors) * 100
    
    # Compare and print results
    print(f"\nAlone (FamilySize=1) survivors: {alone_survivors}")
    print(f"With Family (FamilySize>1) survivors: {family_survivors}")
    print(f"Alone survival rate among survivors: {round(alone_survival_rate, 2)}%")
    print(f"With Family survival rate among survivors: {round(family_survival_rate, 2)}%")
    
    if alone_survivors > family_survivors:
        print("Insight: Traveling alone had higher survival rate among survivors.")
    elif family_survivors > alone_survivors:
        print("Insight: Traveling with family had higher survival rate among survivors.")
    else:
        print("Insight: Alone and family had equal survival rates.\n")
    
    return family_size_counts, alone_survivors, family_survivors, alone_survival_rate, family_survival_rate

# Apply family size analysis
print("             FAMILY SIZE ANALYSIS")
family_size_counts, alone_survivors, family_survivors, alone_survival_rate, family_survival_rate = family_size_analysis(new_data_set, total_survivors)


# ...existing code...

# 6. Combination analysis
# Compare survival outcomes across class, gender, and age

def combination_analysis(
    df,
    total_survivors,
    total_males_survived,
    total_females_survived,
    first_class_survivals,
    second_class_survivals,
    third_class_survivals,
):
    """
    Combines class, gender, and age insights to compare survival outcomes.
    """
    survived = df[df["Survived"] == True]

    # Counts of survivors by class and gender
    class_gender_counts = survived.groupby(["Pclass", "Sex"])["PassengerId"].count().unstack(fill_value=0)

    def group_count(pclass, sex):
        if pclass in class_gender_counts.index and sex in class_gender_counts.columns:
            return int(class_gender_counts.loc[pclass, sex])
        return 0

    female_first_class_survivors = group_count(1, "female")
    male_first_class_survivors = group_count(1, "male")
    female_second_class_survivors = group_count(2, "female")
    male_second_class_survivors = group_count(2, "male")
    female_third_class_survivors = group_count(3, "female")
    male_third_class_survivors = group_count(3, "male")

    # Average age for survivor subgroups
    avg_age_by_class = survived.groupby("Pclass")["Age"].mean()
    avg_age_by_gender = survived.groupby("Sex")["Age"].mean()

    avg_age_first_class_survivors = avg_age_by_class.get(1, np.nan)
    avg_age_second_class_survivors = avg_age_by_class.get(2, np.nan)
    avg_age_third_class_survivors = avg_age_by_class.get(3, np.nan)
    avg_age_female_survivors = avg_age_by_gender.get("female", np.nan)
    avg_age_male_survivors = avg_age_by_gender.get("male", np.nan)

    # Percent shares
    female_first_class_share_of_survivors = (
        female_first_class_survivors / total_survivors * 100
        if total_survivors
        else 0
    )
    female_first_class_share_of_first_class = (
        female_first_class_survivors / first_class_survivals * 100
        if first_class_survivals
        else 0
    )
    female_first_class_share_of_females = (
        female_first_class_survivors / total_females_survived * 100
        if total_females_survived
        else 0
    )

    print("Combination analysis: class + gender + age")
    print("Survivor counts by class and gender:")
    for pclass in [1, 2, 3]:
        male_count = group_count(pclass, "male")
        female_count = group_count(pclass, "female")
        total_count = male_count + female_count
        print(f"  Pclass {pclass}: male={male_count}, female={female_count}, total={total_count}")

    print("\nFirst-class survivors by gender:")
    print(f"  Female first-class survivors: {female_first_class_survivors}")
    print(f"  Male first-class survivors:   {male_first_class_survivors}")
    print(
        f"  Female first-class share of all survivors: {round(female_first_class_share_of_survivors, 2)}%"
    )
    print(
        f"  Female first-class share of first-class survivors: {round(female_first_class_share_of_first_class, 2)}%"
    )
    print(
        f"  Female first-class share of female survivors: {round(female_first_class_share_of_females, 2)}%"
    )

    print("\nAverage age of survivors by class:")
    print(f"  1st class: {round(avg_age_first_class_survivors, 2)}")
    print(f"  2nd class: {round(avg_age_second_class_survivors, 2)}")
    print(f"  3rd class: {round(avg_age_third_class_survivors, 2)}")

    print("\nAverage age of survivors by gender:")
    print(f"  Female survivors: {round(avg_age_female_survivors, 2)}")
    print(f"  Male survivors:   {round(avg_age_male_survivors, 2)}")

    if female_first_class_survivors > male_first_class_survivors:
        print(
            "\nInsight: More female survivors were in first class than male survivors."
        )
    else:
        print(
            "\nInsight: More male survivors were in first class than female survivors."
        )

    if avg_age_first_class_survivors < avg_age_female_survivors:
        print(
            "Insight: First-class survivors were younger on average than female survivors."
        )
    else:
        print(
            "Insight: First-class survivors were older on average than female survivors.\n"
        )

    return {
        "class_gender_counts": class_gender_counts,
        "female_first_class_survivors": female_first_class_survivors,
        "male_first_class_survivors": male_first_class_survivors,
        "female_second_class_survivors": female_second_class_survivors,
        "male_second_class_survivors": male_second_class_survivors,
        "female_third_class_survivors": female_third_class_survivors,
        "male_third_class_survivors": male_third_class_survivors,
        "avg_age_first_class_survivors": avg_age_first_class_survivors,
        "avg_age_second_class_survivors": avg_age_second_class_survivors,
        "avg_age_third_class_survivors": avg_age_third_class_survivors,
        "avg_age_female_survivors": avg_age_female_survivors,
        "avg_age_male_survivors": avg_age_male_survivors,
    }


# Apply combination analysis
print("\n             COMBINATION ANALYSIS")
combination_results = combination_analysis(
    new_data_set,
    total_survivors,
    total_males_survived,
    total_females_survived,
    first_class_survivals,
    second_class_survivals,
    third_class_survivals,
)
