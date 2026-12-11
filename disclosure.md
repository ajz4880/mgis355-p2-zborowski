# AI Disclosure – That A Boy Goaltending
**Alex Zborowski | MGIS 355 – Project 2**

## How I Used AI

Throughout this project, I used ChatGPT and GitHub Copilot to assist with data preparation, Python development,
troubleshooting, documentation, and the development of my Streamlit application.

I used ChatGPT to help break the project into individual steps and develop instructions for GitHub Copilot. Copilot then generated Python code based on those instructions.

## My Contributions

I selected the business problem based on my experience as a lacrosse goalie and the owner of That A Boy Goaltending.

I chose to focus on shot difficulty and historical shot frequency using real PLL data rather than continuing with the synthetic data approach proposed in my original checkpoint.

I did the research and found all the data, reviewed the outputs, tested the application, and worked through corrections throughout the development process.

## AI Errors and Corrections

One error I identified was that the AI-generated application described a shot as likely to be a goal even when its predicted goal probability was only 50%.

This was misleading because the selected threshold of 0.65 represents a conservative coaching decision rather than the
most probable shot outcome.

I corrected this by replacing the predicted outcome message with a recommendation for either additional or standard training attention.

Another correction involved calculating the supported input ranges using only the 2019 training dataset rather than
combining the training and validation datasets.

## Independent Judgment and Verification

I used my coaching experience to evaluate whether the model's recommendations were practical and relevant.

Although logistic regression performed better than the baseline on some predictive metrics, it did not reduce
testing cost. Rather than changing the model to produce more favorable results, I retained the original model and acknowledged its limitations.

I verified the calculations in my notebook and manually tested the application's interactive components. AI assisted with the code development, but I reviewed the results and accept responsibility for the final project.