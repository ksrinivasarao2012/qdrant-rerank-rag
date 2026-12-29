# Duplicate benchmark: review

Reviewer: Claude (LLM) — read both titles and the first ~400 characters of both question bodies; not a human review. Date: 2026-12-25.

Each of the 300 sampled pairs was labelled:

- **SAME**: same question; the original's answers would answer it -> kept, category 'duplicate'
- **VAGUE_TITLE**: same question per the bodies, but the duplicate's title alone is too vague -> kept, category 'duplicate_vague'
- **RELATED**: overlapping topic, but the original's answers don't really answer it -> removed
- **WRONG**: unrelated / bad link -> removed

Result: 253 SAME (kept, `duplicate`), 8 VAGUE_TITLE (kept, `duplicate_vague`), 36 RELATED and 3 WRONG (removed, see `golden_duplicates_rejected.json`).

Below are all 47 non-SAME decisions, so they can be double-checked by a person.

| id | label | Query (duplicate title) | Original title |
|---|---|---|---|
| dup_002 | VAGUE_TITLE | Summation representation for multivariate regressions (or other time-saving techniques) | Efficient online linear regression |
| dup_004 | RELATED | Tests significative with parametric calculations and non-significative with non-parametric ones! | Comparing smoke and hormones level in two groups of people. Which test? |
| dup_005 | VAGUE_TITLE | Conditional Expectation for Probability Distribution | How is the minimum of a set of IID random variables distributed? |
| dup_021 | RELATED | A simple optimization problem | Why do normal equations always have at least one solution? |
| dup_022 | VAGUE_TITLE | exact percentage change for the estimated COOP effect | Am I interpreting this coefficient correctly? |
| dup_029 | RELATED | $R^2$ equals square of correlation between observed and fitted responses | Does the slope of a regression between observed and predicted values always equal the $R^2$ of the original model? |
| dup_032 | VAGUE_TITLE | OLS with categorical variables | When is it ok to remove the intercept in a linear regression model? |
| dup_053 | VAGUE_TITLE | How can my regression coefficients be so far from the underlying model? | How to interpret coefficients from a polynomial model fit? |
| dup_058 | VAGUE_TITLE | Transformation methods : cumulative distribution function | Probability density of sum of two beta random variables |
| dup_062 | RELATED | Comparing two groups with different size on multiple continuous variables | Does one need to adjust for multiple comparisons when using MANOVA? |
| dup_068 | RELATED | How to fit a distribution of censored data? | Modelling when the dependent variable has a "cut-off" |
| dup_071 | RELATED | Principal Component Analysis handled multicolinearity in data | Making sense of principal component analysis, eigenvectors & eigenvalues |
| dup_072 | RELATED | Mahalanobis distance: What if S is not invertible? | Ways to measure distance from multivariate Gaussian (Mahalanobis distance) |
| dup_077 | RELATED | Conditional probability for Gaussian | completing the square for Gaussian multivariate estimation |
| dup_088 | RELATED | Approximate likelihood of covariance matrix by bootstrapping? | Questions on parametric and non-parametric bootstrap |
| dup_100 | RELATED | Why should boostrap sample size equal the original sample size? | Choosing the number of bootstrap resamples |
| dup_120 | WRONG | Does ordering matter for logistic regression features (Titanic problem on Kaggle)? | What is the correct way to use train, validation and test set when comparing classifiers? |
| dup_121 | RELATED | Can you generalize a function? | Flexible and inflexible models in machine learning |
| dup_134 | RELATED | Where do the values for t tables come from? | How to approximate the student-t CDF at a point without the hypergeometric function? |
| dup_136 | RELATED | Estimate parameters from truncated normal sample | How to model this odd-shaped distribution (almost a reverse-J) |
| dup_149 | RELATED | Is a T-test appropriate for comparing two monthly data sets of mean values where one set is a subset of the other? | How to statistically compare two time series? |
| dup_152 | RELATED | Obtaining Standard Errors in Optim() in R | Residual standard error difference between optim and glm |
| dup_154 | RELATED | Question about Validation Set for hyperparameter tuning | How to obtain optimal hyperparameters after nested cross validation? |
| dup_157 | RELATED | How do I determine the likelihood of a single measurement coming from a known distribution? | Is there a statistical test to compare two samples of size 1 and 3? |
| dup_163 | RELATED | change a categorical variable to a numeric variable in Stata | Calculate E[X] from incomplete data? |
| dup_168 | RELATED | Need help understanding what a natural log transformation is actually doing and why specific transformations are required for linear regression | Regression: Transforming Variables |
| dup_178 | RELATED | Ridge regression is similar to Linear regression | How to derive the ridge regression solution? |
| dup_181 | RELATED | How does Polynomial Regression work? | What algorithm is used in linear regression? |
| dup_192 | RELATED | From log.normal to normal | Calculate variance and standard deviation for Log Normal Distribution |
| dup_196 | RELATED | Are Conv nets suitable for Regression? | What should I do when my neural network doesn't generalize well? |
| dup_204 | WRONG | Normally its easy to solving mean and covariance of Bernoulli Distribution but how we do when its Bernoulli Distribution vector in below Questions? | What is the variance of the weighted mixture of two gaussians? |
| dup_211 | VAGUE_TITLE | General Questions on Measure Theory | Why do we need sigma-algebras to define probability spaces? |
| dup_216 | RELATED | Is variable contribution to the top principal components a valid method to asses variable importance in a k-means clustering? | What is the relation between k-means clustering and PCA? |
| dup_227 | RELATED | Can you use Cox Regression to model non-linear relationships? | Why is polynomial regression considered a special case of multiple linear regression? |
| dup_228 | RELATED | How to explain an important feature of Decision Tree? | Obtaining knowledge from a random forest |
| dup_231 | RELATED | How is the likelihood different from the posterior? | What is the reason that a likelihood function is not a pdf? |
| dup_237 | RELATED | Kurtosis and Skewness for 2 or more samples' combination | Combining two covariance matrices |
| dup_239 | WRONG | Calculate $ E(Y) $ when $ Y = max(X, 2\theta - X ) $ | Can anyone clarify the concept of a "sum of random variables" |
| dup_248 | RELATED | What is the meaning of these subscripts in iid random variables? | What is meant by a "random variable"? |
| dup_249 | RELATED | How can orthogonal factors explain more than 100% of the variance? | Very different results of principal component analysis in SPSS and Stata after rotation |
| dup_255 | RELATED | What if learning rate is too small or large in machine learning problems? | what is vanishing gradient? |
| dup_258 | RELATED | Gaussian Process Classification | Why do we use logistic regression instead of linear regression? |
| dup_263 | RELATED | Get probability distribution function from density function and calculate the cumulative value | What exactly is a distribution? |
| dup_275 | RELATED | Is the mixture of two Gaussians with same mean also Gaussian? | Can Gaussian mixture models with different amount of populations have the same pdf |
| dup_277 | RELATED | How would you scale binary variables? | Ridge\Lasso -- Standardization of dummy indicators |
| dup_290 | VAGUE_TITLE | If you condition on O, you stop the flow of information from which arrow into or out of O? | Why doesn't this work as a backdoor? |
| dup_299 | RELATED | Advice on Gaussian Process Classifier optimisation best practises? | hyper parameter optimization grid search issues |
