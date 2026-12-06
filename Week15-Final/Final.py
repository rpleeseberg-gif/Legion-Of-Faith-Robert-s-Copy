### Final Project. Predicting Movie Ratings using Backpropagation

import numpy as np
import pandas as pd

print("Part 1: Cleanup, Input List, and Splits")
# This first block of code is all meant to clean the massive dataset we have. Removing any rows without information as well as making sure we have all of our input values
# We also will normalize all input values so we are not favoring any 1 input too much to start (looking at you two budget and revenue). For the splits, I mean we take the 
# huge data and split is 60/40. 60% of the remaining values post cleanup will be training and 40% will be testing.

# read's dataset into a dataframe
df = pd.read_csv("Week15-Final/Knight's Quest Data.csv") 

print(("\n"),(df.head())) # prints the first 6 lines of the file to make sure it is correct. Should always print the following:
#              title  vote_average release_date     revenue  runtime     budget                                       genres
# 0        Inception         8.364   2010-07-15   825532764      148  160000000           Action, Science Fiction, Adventure
# 1     Interstellar         8.417   2014-11-05   701729206      169  165000000            Adventure, Drama, Science Fiction
# 2  The Dark Knight         8.512   2008-07-16  1004558444      152  185000000               Drama, Action, Crime, Thriller
# 3           Avatar         7.573   2009-12-15  2923706026      162  237000000  Action, Adventure, Fantasy, Science Fiction
# 4     The Avengers         7.710   2012-04-25  1518815515      143  220000000           Science Fiction, Action, Adventure

# Print the Column names - Expect::: Index(['title', 'vote_average', 'release_date', 'revenue', 'runtime', 'budget','genres'], dtype='str')
print("\nColumns in Dataset: ")
print(df.columns)

# Print the number of rows and columns - Expect::: (1538765, 7) 
print("\nDataset Shape:")
print(df.shape)

# Remove all rows with entries less than 1 or are empty in the event of no title, release date, or genre. Should end up with 10375 rows
df = df[(df["vote_average"] > 1) & (df["revenue"] > 1) & (df["runtime"] > 1) & (df["budget"] > 1)]
df = df.dropna(subset=["title", "genres", "release_date"])
print ("\nRemaining Rows:")
print ( df.shape)

# create a set for each unique genre. Necessary becuase a lot of these films have 4+ genres per film.
unique_genres = set()

# loop through each movie's genres
for genre_string in df["genres"]:
    # skip empty rows just in case there are any we missed post cleaing
    if pd.isna(genre_string):
        continue
    # split genres apart
    genres = genre_string.split(",")
    # add each genre to set
    for genre in genres:
        unique_genres.add(genre.strip())

# Show how many genres we have from the remianing 10375 entires
print("\nGenres Found:")
print(sorted(unique_genres))

print("\nTotal Genres:")
print(len(unique_genres))

# Create a sorted list of all genres
genre_list = sorted(unique_genres)

# create a column for each genre
for genre in sorted(genre_list):
    df[genre] = 0

# fill all genre columns
for index, row in df.iterrows():
    # split movie genres
    movie_genres = row["genres"].split(", ")
    # set matching genres to 1
    for genre in movie_genres:
        df.loc[index, genre] = 1

# Display a sample. The ... in the chart is a pandas limit. Each 1 in the row should match up with the genres listed for this same sample above
print(df[["title"] + genre_list].head())

# Ectract the year from each release date. Important becuase the rating might correlate to the year it came out. Personally I think this will be the least impactful category.
df["release_date"] = pd.to_datetime(df["release_date"])
# col for release yr
df["release_year"] = df["release_date"].dt.year

# verify
print(("\n"),df[["release_date", "release_year"]].head())

# test to show that all of our code above works minus genres
print(("\n"),df[[
    "title",
    "release_year",
    "budget",
    "revenue",
    "runtime",
    "vote_average"
]].head())

# Final Input List
# Genres
genre_columns = genre_list

# Numerical
numerical_columns = ["budget", "revenue", "runtime", "release_year"]

# Input List
input_columns = genre_columns + numerical_columns
print("\nTotal Inputs:", len(input_columns)) # Expect 23

# Shuffle the dataset but keep results reproducible
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Normalize values so the large numeric values are on the same scale as genre which is just binary. 
df["revenue"] = (df["revenue"] - df["revenue"].min()) / (df["revenue"].max() - df["revenue"].min())
df["runtime"] = (df["runtime"] - df["runtime"].min()) / (df["runtime"].max() - df["runtime"].min())
df["budget"] = (df["budget"] - df["budget"].min()) / (df["budget"].max() - df["budget"].min())
df["release_year"] = (df["release_year"] - df["release_year"].min()) / (df["release_year"].max() - df["release_year"].min())

# Normalize ratings from 0-10 into 0-1 so we can use sigmoid at the output layer
df["vote_average"] = df["vote_average"] / 10

# Input matrix
X = df[input_columns].to_numpy()

# Target ratings
y = df["vote_average"].to_numpy()

print("\nX shape:", X.shape) # Expect (10375, 23)
print("y Shape:", y.shape) # Expect (10375,)

# Training and Testing sizes

split_index = int(len(X) * 0.60)

X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

print("\nTraining Samples:", len(X_train)) # Expect 6225
print("Testing Samples:", len(X_test)) # Expect 4150

# Save cleaned dataset

df.to_csv("cleaned_movie_dataset.csv", index=False)

print("\nDataset saved.")

print("\n\n\nPart 2: Network Architecture and First Forward Pass")
# In here, we have built the framework for the forward pass and even test the first one. Everything below is meant to help us with the 
# part of the process that gets us the predictions. However we will eventually see that the end result is a lot of the same number. This is 
# to be expected as the very first pass should result in a lot of the same value due to all of the weights being so miniscule.

# Network Architecture
input_size = 23
hidden_size = 12
output_size = 1

# Make initial weights identical every run
np.random.seed(42)

# Assign random weights to connect the layers. All of them get shrunk down to be very close to 0 to prevent bouncing out of the target.
weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.01
weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.01

# Sgimoid Activation Function - Compress values to between 0 and 1
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Forward Pass Function
# Takes a batch of data and runs it through the network to generate prediction
def forward_pass(X_batch, weights_input_hidden, weights_hidden_output):
    # Calculate hidden layer values
    hidden_input = np.dot(X_batch, weights_input_hidden)

    # Activate hidden neurons
    hidden_output = sigmoid(hidden_input)

    # Calculate output neuron values
    final_input = np.dot(hidden_output, weights_hidden_output)

    # Final predictions
    predictions = sigmoid(final_input)

    return (hidden_input, hidden_output, final_input, predictions)

# Batch Size
batch_size = 2000

# First Training Batch
X_batch = X_train[:batch_size]

# Reshape ratings into a col
y_batch = y_train[:batch_size].reshape(-1, 1)

# Titles corresponding to this batch
# Useful for debugging predictions
titles_batch = df["title"][:batch_size].reset_index(drop=True)

# Test to see if forward_pass() works
hidden_input, hidden_output, final_input, predictions = forward_pass(X_batch, weights_input_hidden, weights_hidden_output)

# Verify Dim
print("\nInput-Hidden Shape:")
print(weights_input_hidden.shape)
print()
print("Hidden-Output Shape:")
print(weights_hidden_output.shape) # (23, 12) and (12, 1) are the expected outputs for this test

print("\nX Batch Shape:", X_batch.shape)
print("y Batch Shape:", y_batch.shape) # Expect (2000, 23) and (2000, 1)

print("\nHidden Output Shape:")
print(hidden_output.shape) # Expect (2000, 12)

print("\nPrediction Shape:")
print(predictions.shape) # Expect (2000, 1)

# Show first 10 preds and the average of the first batch on the first pass. We won't comment this test out.
# What we find after this is that we have a lot of values right around 5.013. With our tiny weights, sigmoid gets a 0 which is comes out as 0.5
# in our actual result. The weights will properly adjust more on future runs. We keep he first pass here as well because we want to know how much
# this needs to grow to get more accurate. We also show the avg points off per guess in the batch and how accurate the batch was in the first
# guess. What you will see post this test is high accuracy, meaning a lot of our batch is between 3.5 and 6.5 actual rating, compared to the 5.013
# rating we generally predict on the first run.
print("\nFirst 10 Predictions:\n")

for i in range(10):
    predicted_rating = round(predictions[i][0] * 10, 3)
    actual_rating = round(y_batch[i][0] * 10, 3)
    print(f"{titles_batch[i]}", f" | Predicted: {predicted_rating}", f" | Actual: {actual_rating}")

# Calculate first-pass error

# This will be AVG points off in our guess
predicted_ratings = predictions * 10
actual_ratings = y_batch * 10

mae = np.mean(np.abs(predicted_ratings - actual_ratings))

# This will be avg % off
accuracy = (1 - np.mean(np.abs(predicted_ratings - actual_ratings) / 10)) * 100

print("\nFirst-Pass MAE:")
print(round(mae, 3)) 

print("\nEstimated Accuracy:")
print(round(accuracy, 2), "%")

# Added this to show the predicted and actual average scores of the first batch. Since the avg seems to be 5, 
# we should expect something maybe a little higher around the 6.5 range given we removed most movies that would have obscenely low ratings.
print("\nAverage Predicted Rating:")
print(round(np.mean(predicted_ratings), 3))

print("\nDataset Average Rating:")
print(round(np.mean(y_batch) * 10, 3))

print("\n\n\nPart 3: Backpropagation Implementation")
# This is where we figure out what knobs need adjusting and how much. But we don't adjust them yet. 

# Deriv of the sigmoid function
def sigmoid_deriv(x):
    return x * (1 - x)

# Backpropagation Function
# takes preds and actual vlaues and determines which neurons contributed to the pred error

def backpropagation(predictions, y_batch, hidden_output, weights_hidden_output):
    # Compare pred vs actual
    output_error = predictions - y_batch

    # Solve for output delta so we see how responsible it was for the error
    output_delta = output_error * sigmoid_deriv(predictions)

    # Create the Hidden Error Matrix
    # push error through the hidden weights
    hidden_error = np.dot(output_delta, weights_hidden_output.T)

    # Solve for hidden delta to see how much it caused the error
    hidden_delta = hidden_error * sigmoid_deriv(hidden_output)

    return (output_error, output_delta, hidden_error, hidden_delta)

# Test to see if backpropagation() works

(output_error, output_delta, hidden_error, hidden_delta) = backpropagation(predictions, y_batch, hidden_output, weights_hidden_output)

# Verification Prints
print("\nOutput Error Shape:")
print(output_error.shape)

print("\nFirst 10 Output Errors:")
print(output_error[:10])

print("\nOutput Delta Shape:")
print(output_delta.shape)

print("\nFirst 10 Output Deltas:")
print(output_delta[:10])

print("\nHidden Error Shape:")
print(hidden_error.shape)

print("\nHidden Delta Shape:")
print(hidden_delta.shape)

print("\nFirst Hidden Delta Row:")
print(hidden_delta[0])

print("\n\n\nPart 4: Gradient Descent and Weight Updates")
# The following section will update the weights based on the information we gained in the previous step.

# Learning rate. Shows how aggressively weights are changed
learning_rate = 0.01

# Weight Update Function
# Takes the values generated in part 3 and applies them to network weights
def update_weights(hidden_output, output_delta, X_batch, hidden_delta, weights_hidden_output, weights_input_hidden, learning_rate):

    # Update the Hidden to Output weights
    weights_hidden_output -= learning_rate * np.dot(hidden_output.T, output_delta)

    # Update Input to Hidden Weights
    weights_input_hidden -= learning_rate * np.dot(X_batch.T, hidden_delta)

    return(weights_hidden_output, weights_input_hidden)

# Test to see if update_weights() works

(weights_hidden_output, weights_input_hidden) = update_weights(hidden_output, output_delta, X_batch, hidden_delta, weights_hidden_output, weights_input_hidden, learning_rate)

# Verify dims post update
print("\nUpdated Input-Hidden Shape:", weights_input_hidden.shape)
print("\nUpdated Hidden-Output Shape:", weights_hidden_output.shape)

# Sample Weight Changes. We want to see the update
print("\nSample Updated Input-Hidden Weights:", weights_input_hidden[:3, :3])
print("\nSample Updated Hidden-Output Weights:", weights_hidden_output[:3])

# Verify Weights did not grow or shrink too much
print("\nInput-Hidden Weight Range:")
print("Min:", np.min(weights_input_hidden))
print("Max:", np.max(weights_input_hidden))

print("\nHidden-Output Weight Range:")
print("Min:", np.min(weights_hidden_output))
print("Max:", np.max(weights_hidden_output))

print("\n\n\nPart 5: Training Loop")
# The following section is all about looping through our training data to get it more accurate with each run through. A lot of the prints above were just tests to see if it worked. 
# Now we actually run it to see results. TLDR, Parts 1-4 = Framework and functionality tests. Parts 5-6 = Implementation and Results

# Training settings - Some nums are being reiterated just to be safe
epochs = 20
batch_size = 2000 # 4 batches per epoch. The 4th batch is tiny on purpose. Makes more noise on purpose. Slows down training slightly but I think it helps it more in the long run 
# since the first 3 are on such big batches
learning_rate = 0.01

# Some training history that will be useful for graphing later
training_mae_history = []
training_accuracy_history = []

# Training loop

for epoch in range(epochs):
    total_mae = 0
    batches_processed = 0

    # Process every batch in the data set
    for start in range(0, len(X_train), batch_size):
        end = start + batch_size

        X_batch = X_train[start:end]
        y_batch = y_train[start:end].reshape(-1, 1)

        ## Froward Pass
        (hidden_input, hidden_output, final_input, predictions) = forward_pass(X_batch, weights_input_hidden, weights_hidden_output)

        # Calculate MAE for this batch
        predicted_ratings = predictions * 10
        actual_ratings = y_batch * 10

        batch_mae = np.mean(np.abs(predicted_ratings - actual_ratings))

        total_mae += batch_mae
        batches_processed += 1

        ## Backpropagation
        (output_error, output_delta, hidden_error, hidden_delta) = backpropagation(predictions, y_batch, hidden_output, weights_hidden_output)

        ## Weight Updates
        (weights_hidden_output, weights_input_hidden) = update_weights(hidden_output, output_delta, X_batch, hidden_delta, weights_hidden_output, weights_input_hidden, learning_rate)

    # ==========================
    # End Of Epoch Statistics
    # ==========================

    epoch_mae = total_mae / batches_processed

    training_mae_history.append(epoch_mae)

    epoch_accuracy = (1 - (epoch_mae / 10)) * 100

    training_accuracy_history.append(epoch_accuracy)

    print(f"Epoch {epoch + 1}/{epochs}", f" | MAE: {epoch_mae:.3f}", f" | Accuracy: {epoch_accuracy:.2f}%")

print("\n\nFirst 10 Predictions From Each Training Batch After Training")
for start in range(0, len(X_train), batch_size):
    end = start + batch_size
    X_batch = X_train[start:end]
    y_batch = y_train[start:end].reshape(-1, 1)

    # Grab matching titles
    titles_batch = (df["title"].iloc[start:end].reset_index(drop=True))
    (hidden_input,hidden_output, final_input, predictions) = forward_pass(X_batch, weights_input_hidden, weights_hidden_output)

    print(f"\nBatch {(start // batch_size) + 1}")

    for i in range(min(10, len(predictions))):
        predicted_rating = round( predictions[i][0] * 10, 3)
        actual_rating = round( y_batch[i][0] * 10, 3)

        print(f"{titles_batch.iloc[i]}", f" | Predicted: {predicted_rating}", f" | Actual: {actual_rating}")

print("\n\n\nPart 6: Testing and Evaluation")
# This section evaluates the trained model against the remaining 4150 films not in the training data. There will be no updates this time as we only want performance results.
# The big test will be to see how much it improves from the 83% accuracy and 1.6 points off per entry it was.

# Test Settings
test_batch_size = 1050

# Evaluation Function
# Runs the trained network agains the testing data and reports the overall performance of the model
def evaluate_model(X_test, y_test, weights_input_hidden, weights_hidden_output, test_batch_size):
    total_mae = 0
    batches_processed = 0
    all_predictions = []
    all_actuals = []

    for start in range(0, len(X_test), test_batch_size):
        end = start + test_batch_size
        X_batch = X_test[start:end]
        y_batch = y_test[start:end].reshape(-1, 1)

        # Forward Pass
        (hidden_input, hidden_output, final_input, predictions) = forward_pass(X_batch, weights_input_hidden, weights_hidden_output)

        predicted_ratings = predictions * 10
        actual_ratings = y_batch * 10

        batch_mae = np.mean(np.abs(predicted_ratings - actual_ratings))
        total_mae += batch_mae

        batches_processed += 1

        all_predictions.extend(predicted_ratings.flatten())
        all_actuals.extend(actual_ratings.flatten())

    test_mae = (total_mae / batches_processed)
    test_accuracy = (1 - (test_mae / 10)) * 100

    return (test_mae, test_accuracy, all_predictions, all_actuals)

# Titles associated with the testing set

test_titles = (df["title"].iloc[split_index:].reset_index(drop=True))

# Test to see if evaluate_model() works
(test_mae, test_accuracy, all_predictions, all_actuals) = evaluate_model(X_test, y_test, weights_input_hidden, weights_hidden_output, test_batch_size)

# Verification Prints

print("\nTest MAE:")
print(round(test_mae, 3))

print("\nTest Accuracy:")
print(round(test_accuracy, 2), "%")

print("\nAverage Predicted Rating:")
print(round(np.mean(all_predictions), 3))

print("\nAverage Actual Rating:")
print(round(np.mean(all_actuals),3))

# Show First 10 Test Predictions

print("\nFirst 10 Test Predictions:\n")

for i in range(10):
    predicted_rating = round(all_predictions[i], 3)
    actual_rating = round(all_actuals[i], 3)

    print(f"{test_titles.iloc[i]}", f" | Predicted: {predicted_rating}", f" | Actual: {actual_rating}")