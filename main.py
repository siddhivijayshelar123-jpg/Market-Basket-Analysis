import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori,association_rules,fpgrowth

# Load dataset
df = pd.read_excel(r"C:\Users\user\Downloads\Online Retail.xlsx")
print(df)

#disply the first 5 rows
print(df.head())

# shape of data
print("Shape:", df.shape)

#dataset information
print("info:",df.info())

#check for null-values
print(df.isnull().sum())

#check for duplicated
print("Duplicated:", df.duplicated().sum())

# Remove missing values
df = df.dropna(subset=["InvoiceNo","Description"])

# Remove the cancelled Transction
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove negative and Zeros Quntites
df = df[df["Quantity"] > 0]

# Remove negative and Zeros prices
df = df[df["UnitPrice"] > 0]

# drope duplicate
df = df.drop_duplicates()

print("Cleaned Dataset")
print("Shape:", df.shape)
print(df.tail())

# group the products by invoiceno
transactions = df.groupby("InvoiceNo")["Description"].apply(list)
print(transactions.head())

# convert transactions
te = TransactionEncoder()

te_arrys = te.fit(transactions).transform(transactions)
basket = pd.DataFrame(te_arrys, columns=te.columns_ , index= transactions.index)   # True  means the product was purchased and False means the product was not purchased
print(basket.sample(5)) 

# Apply Apriori
freq1 = apriori(basket, min_support = 0.01 , use_colnames = True)

# Generate association_rules 
rules1 = association_rules(
    freq1,
    metric= "confidence",
    min_threshold=0.30
)
#FP - Growth
freq2 = fpgrowth(basket, min_support = 0.01 , use_colnames= True)
rules2 = association_rules(
    freq2,
    metric= "confidence",
    min_threshold=0.30
)
#Convert to percentage
for rules in [rules1 , rules2]:
    rules['support'] *= 100
    rules['confidence'] *= 100

# Display Apriori rules
print("APRIORI RULES")
print(rules1[["antecedents" , "consequents" , "support" ,"confidence" , "lift"]].round(2).to_string(index = False))

#Display FP - Growth rules
print("\nFP-GROWTH RULES:")
print(rules2[["antecedents" , "consequents" , "support" ,"confidence" , "lift"]].round(2).to_string(index = False))

# create a product recommendation function

def recommend_product(product):

    result = rules[
        rules["antecedents"].apply(
            lambda x : product in x
        )
    ]
    if result.empty:
        print("No recommendations found for:",product)
        return

    result = result.sort_values(
        by = "lift",
        ascending=False
    )

    for _, row in result.head(5).iterrows():

        print(
            "If customer buys" , product,
            "recommend:" , list(row["consequents"]) ,
            "| Confidence:",
            round(row["confidence"] * 100 , 2),"%",
            "| Lift:",
            round(row["lift"],2)
        )
recommend_product("WHITE BREAD")

top_products = df["Description"].value_counts().head(10)

# bargraph of top 10 frequently purchased products
plt.figure(figsize=(10, 5))
sns.barplot(
    x=top_products.values,
    y=top_products.index
)

plt.title("Top 10 Frequently Purchased Products")
plt.xlabel("Purchase Count")
plt.ylabel("Product")

plt.tight_layout()
plt.savefig("graphs/top_products.png")
plt.show()

# horizontal barghraph for top association rules
top_rules = rules.sort_values(
    by = "confidence",
    ascending=False
).head(10)

labels = [
    str(list(a)) + "->" + str(list(c))
    for a,c in zip (
        top_rules["antecedents"],
        top_rules["consequents"]
    )
]
plt.figure(figsize=(12,6))
plt.barh(
    labels,
    top_rules["confidence"] * 100
)
plt.xlabel("confidence (%)")
plt.title("Top 10 Product Association Rules")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("graphs/top_rules.png")
plt.show()