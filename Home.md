Machine learning applications have both a training and a production data pipeline, which are very similar sequences of transformations for making data not only feasible for joining model training or for feeding a trained model, but also for optimizing the performance of developed models. After creating features from raw data (**feature engineering**) and after appropriately transforming the input variables (**data pre-processing**), **selection of features** can take place so only the most meaningful variables remain for training the model.
<br>
<br>
From the complete collection of input variables available by the start of the data modeling pipeline, selecting only a subset of variables brings the following improvements:
* **Training time:** the more input variables are fed into learning algorithms, the more time they will demand for fitting a model. Consequently, features selection implies in more efficient experimentation, model training and retraining.
* **Computational complexity:** reducing the number of input variables helps to use less memory during model training, reducing the computational requirements for data modeling.
* **Interpretability:** fitting a model using less features helps to explain individual and global predictions and to interpret the model in production. Either if one uses tools intrinsic to the learning algorithm or extensions to produce explanations, the explanation and interpretations tasks become easier to solve. As a corollary, the discover of new knowledge for the application domain is more likely to happen with low dimensionality.
* **Performance:** keeping less redundant, more relevant features can also improve model accuracy, which also follows from the reduce in overfitting as less inputs are used to train the model. Besides, debugging the model becomes easier, which can further improve model performance.

This selection of variables is more of a *pre-selection*, since it is possible to produce a latter form of selection by applying some **regularization** technique that discriminates between relevant and non-relevant input variables. L1-regularization for logistic regression models and GBM with learning rate smaller than one imply that only a subset of input variables will effectively contribute for predicting the response variable.
<br>
<br>
Irrespective of these approaches for features selection, it is always necessary to implement an **early selection of variables**<a id='early_selection'></a>, where domain-based knowledge and basic statistical procedures help filtering the most promising input variables. *Context understanding* may help picking those features that are expected to have strong relationship with the response variable, in addition to definining which of them are expected to be noisy or which that should become unavailable in the future. When it comes to basic statistical procedures, one shoud always drop all (numerical) variables that have a *variance*, evaluated on training data, smaller than some predefined threshold. Analagously, any feature having a share of *missing values*, evaluated on training data, higher than some predefined threshold (say, 95%) should also be disregarded.
<br>
<br>
Focusing on features selection as implemented after feature engineering and data pre-processing and before data modeling, there are several distinct approaches and methods available, ranging from not implementing any further selection at all to exaustive and sophisticated algorithms. Between these two extremes, more lightweighted, analytical methods make use of statistical procedures, such as pair-wise correlation (relating inputs or the output variable) or univariate modeling.
<br>
<br>
It is worth notice that features selection techniques may be either replaced or complemented by **feature extraction** or **feature learning** methods, which consist of automated techniques for converting raw data into relevant features for data modeling. These methods are specially important for *unstructured data*, where instances represent images, texts, or audio. Here, the goal is to present, discuss and assess methods for feature selection, after which a specific project should be developed for those automated methods, such as the use of *autoencoders* for dimensionality reduction. While features selection for tabular data represents dropping some columns of the dataset previous to model estimation, for unstructured data features selection can be seen as focusing on major components of the output (the most relevant pixes for images, and so on).
<br>
<br>
In fact, features selection is a particular class of procedures for dimensionality reduction, since from $p$ distinct input variables, we end up with only $p^* \leq p$ features. Therefore, instead of such techniques one may apply unsupervised learning methods such as *principal components analysis (PCA)*.
<br>
<br>
Finally, two aspects should be mentioned prior to the presentation of alternatives for features selection. First, any procedure for selecting features is included only in data pipeline for training models, differently from tasks of feature engineering and data transformation. Second, even though "features" and "input variables" are used interchangeably, here and in many other sources, they can be seen as different formats of transformed data.
<br>
<br>
An entity, or an instance, or an observation is a unique empirical object that can be depicted as a data point $(y, z)$, where $y$ is a real value (or vector) of an output variable and $z \in \mathbb{R}^k$ is a real vector of **attributes**, observable characteristics describing the instance. Since this is raw data, many mathematical operations can be applied to $z$, producing a vector $w \in \mathbb{R}^p$ ($p > k$) of **features**. After applying methods of features selection, extraction or learning, we finally come up with a vector $x \in \mathbb{p^*}$ ($p^* \gtreqless p$) of **input variables**. Therefore, irrespective of which term is used, either "feature" or "input", what really matters is that features selection is a way for getting from features $w$ a final vector of input variables $x$ for training a learning algorithm.

----------------------
**Approaches**

Before presenting specific methods, it is important to discuss different **approaches for feature selection**<a id='approaches'></a>. As mentioned, a first alternative is to simply use *all features available*. A second approach is to use *knowledge of the application domain* to select only those features which are expected to gather the major useful information present in the data. As this [article](https://towardsdatascience.com/feature-selection-exhaustive-vs-cherry-picked-7125c50e7ccf) shows, if explainability and interpretability are a crucial aspect of the machine learning application, an intuitive selection of only a small subset of features may be preferable than applying complex methods for feature selection. Another context where this manual selection of special features seems appropriate is during initial development stages of the machine learning system, where time and effort should be spent on several distinct building blocks. Finally, insight-oriented applications, where inferring knowledge from the data is the main objective, should not make use of automated methods for feature selection. Therefore, *exaustive and sophisticated approaches* are more suited for improving model performance and model operation (systematic training and retraining). Next, methods for such automatic features selection are presented and discussed.

----------------------
**Methods**

Not only there are plenty of different features selection methods, but diversity also applies for their possible classification into groups of similar alternatives. Here, a methodological approach is assumed, implying in three different classes of methods: *analytical methods*, *supervised learning selection*, and *exaustive methods*. Next, each class and their methods will be extensively discussed, but for a brief introduction analytical methods encompass tools that focus on each input variable at a time, while supervised learning selection identifies the most relevant variables from the entire set of candidates by ranking the feature importances, as given by some learning algorithm, and defining a cutoff for selection. Exaustive methods, in their turn, check on different subsets of input variables in order to identify which of them is the most relevant one.

**Analytical methods**

This class of methods is as simple as powerful for a first approach to feature selection. Their simplicity relies on the fact that only one input variable is assessed at a time, consequently these methods are conceptually simple and computationally straightforward. Their contribution, on the other hand, is given by the capacity of pointing to strictly useless features, as those having too low variances. Therefore, analytical methods can be seen as [filter methods](https://towardsdatascience.com/feature-selection-for-machine-learning-3-categories-and-12-methods-6a4403f86543). Below, we find specific analytical methods and implementations of them that illustrate the properties just mentioned.
1. **Screening based on variances:** assumes that input variables with higher variance better depict the expected diversity to be found on unseen data points. Thus, features with the highest variances can be seen as good candidates to be the most important features during model estimation and generalization. This method, as it is for much of analytical methods, is mainly focused on numerical (continuous) features, whose variances are better defined. Even though, one can easily adapt these tools for categorical attributes. Finally, it is important to normalize data by dividing each training observation by the corresponding average value. Alternatives for implementing this method are as follows:
    * *VarianceThreshold* class from [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.VarianceThreshold.html): using the standard sklearn interface, an object is created by inserting a threshold as its initialization attribute. Then, the object is fitted using the training data, while the transformation over the trained object leads to the data whose rows are all instances and columns are only those with a variance larger than or equal to the threshold.
    <br>
    <br>
    * *VarScreeningNumerical* class from my [Github](https://github.com/m-rosso/unsupervised-features-screening): the usage of this class supports either variance thresholding or the selection of features with the *K* highest variances. Check the documentation for all capabitilies of this class, such as methods for treating outliers while assessing variances and a selection that also accounts for correlation between candidate features.
<br>
<br>
2. **Screening based on correlation between input variables:** this method is appropriate for removing redundant features. Some learning algorithms can have their estimates improved by less correlated input variables, such is the case of linear regression. Computational time and memory consumption are naturally an important benefits from this method.
    * This nice [article](https://towardsdatascience.com/4-part-practical-study-guide-to-sklearn-feature-selection-b959a28d9ef7) presents code for implementing this method.
    <br>
    <br>
    * *CorrScreeningNumerical* class from my [Github](https://github.com/m-rosso/unsupervised-features-screening).
<br>
<br>
3. **Correlation between output and input variables:** this group of analytical methods evalutes the relevance of input variables by looking into how they associate with the target variable. Even though redundancy is not necessarily covered by such methods, relevance is directly assessed, since statistical procedures and tests are used for defining whether the relationship of an input variable with the output variable is strong enough so this candidate feature is expected to contribute with the accuracy of a predictive model. The majority of alternatives within this method is based on statistical tests for measuring the statistical significance of the correlation between output and input variables.
    * *Chi-squared test* of [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.chi2.html): the function *chi2* receives input data (rows given by instances and columns by different features) and output data (rows given by instances) to return either a collection of chi-squared statistics of test or p-values under the null hypothesis that the occurrence of each feature is independent of the output variable (class occurrences). Check further references ([here](https://en.wikipedia.org/wiki/Chi-squared_test) and [here](https://machinelearningmastery.com/chi-squared-test-for-machine-learning/)) for more on chi-squared test.
    <br>
    <br>
    * *F-test* of sklearn ([classification](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.f_classif.html) and [regression](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.f_regression.html#sklearn.feature_selection.f_regression)): the F test has a null hypothesis that sustains no linear dependency between two random variables. More generally, a statistic is computed by comparing the cost function evaluted with and without a given input variable. If the cost function does not statistically increase with the removal of the variable, then it is taken to be irrelevant for explaining changes in the output variable. Concerning sklearn implementation, its structure is similar to that for chi-squared test. Large values of the p-value returned for some feature indicates that it is few relevant for predicting the output. Check further references ([here](https://en.wikipedia.org/wiki/F-test)) for more on the F-test.
    <br>
    <br>
    * *Mutual information test* of [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html): this test also provides a score which the higher the more associated the output is expected to be with the candidate. Sklearn documentation provides all details for implementing this method, but essentially it takes a matrix with inputs and an array with outputs, then it returns the estimated mutual information for each input variable.
    <br>
    <br>
    * *SelectKBest* class of [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html): this class is used to apply any function that produces scores or p-values for tests that measure the relevance of distinct input variables for explaining variances in the output variable. So, for instance, one can declare chi-squared sklearn function together with an integer value for argument *k*. By using the *fit_transform* method of the *SelectKBest* object over a matrix with features and an array with outputs, only those K columns associated with the k-highest chi-squared statistics of test will be selected and returned.
    <br>
    <br>
    * Fisher score of [skfeature-chappers](https://pypi.org/project/skfeature-chappers/) and MultiSURF of [skrebate](https://pypi.org/project/skrebate/): these methods presented in this another nice [article](https://towardsdatascience.com/feature-selection-for-machine-learning-3-categories-and-12-methods-6a4403f86543) check whether instances of the same class have similar values for a given input variable, and whether instances from different classes have sufficiently distinct values for the candidate feature.
<br>
<br>
4. **Models relating the output variable and each of the input variables:** simple, linear models can be fitted and, then, inference procedures can point to the significance of each feature for predicting the output variable. Depending on which model is fitted and on the inference procedure adopted, the same results from the F-test can be achieved. Generally, one can either select only those variables with statistically significant relationship with the output, or only the variables with the K strongest association with the output.

This class of methods takes all available inputs and processes them to perform the supervised learning task at hand. But, instead of using the fitted model as the final one, the analysis of **feature importances** is done in order to select the subset of most relevant variables. Not only relevance is covered by this class of methods, but also redundancy matters, since only one of two (or more) highly correlated features tends to be selected.
<br>
<br>
Here, feature importance may represent coefficients in linear models or weights in tree-based methods. Besides, this selection can be implemented in three different ways: i) features with positive importance for the fitted model are selected; ii) selection of only features with importance larger than some other cutoff; or iii) inputs with the K highest importances are picked.
<br>
<br>
The first alternative, *selecting only features with positive importance for predicting the output*, seems the most straightforward to adopt, since it does not require the definition of further parameters beyond those from the supervised learning algorithm which is selecting features. Regarding the choice of this learning algorithm, it is advisable to pick simple methods, mainly linear models such as Lasso (regression problems) and logistic regression with L1 regularization (classification problems). It is important to notice, however, that the relevance will be then measured only linearly, which may diverge from the main learning algorithm used for the predictive task.
<br>
<br>
The class *SelectFromModel* of [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html) implements the selection of input variables based on feture importances, even though usual train-predict codes can also be easily used for this procedure. The initialization of this class requires the definition of an estimator having *coef_* or *feature_importances_* attributes (or any other related attribute whose name should be declared in *importance_getter* argument), besides of the threshold for selecting features based on the calculated importances and other parameters. After fitting and transforming over the training data, only columns of selected features are returned.
<br>
<br>
This [article](https://towardsdatascience.com/feature-selection-for-machine-learning-3-categories-and-12-methods-6a4403f86543) suggests using interpretable machine learning methods as tools for selecting features. The idea is to focus on those input variables that help the most to explain individual and global predictions. There, the author uses [SHAP values](https://shap.readthedocs.io/en/latest/index.html), but the same would apply for any other explanation method, such as LIME, for instance. That article also presents supervised learning selection as *embedded methods*, since several learning algorithms operate in such a way that features are selected during the learning process.

**Exaustive methods**

While analytical methods usually look into one distinct feature at a time and supervised learning selection evaluates feature importances by taking all of them at the same time, exaustive methods try to identify the most promising subset of features as different combinations are sequentially used to train a model and to calculate performance metrics. [Friedman et al](https://web.stanford.edu/~hastie/Papers/ESLII.pdf) proposes three main strategies of exaustive search:
1. **Best subset selection:** for each possible model size $M \in \{1, 2, ..., p\}$. i.e., for each possible length of features subset, the best collection is chosen according to some metric evaluated on the training data (cost function, for instance). Then, the best model size $M^*$ is defined using a performance metric calculated through validation or cross-validation procedures.
    * The main advantages of best subset selection is that it is conceptually simple and searches among all possible specifications of the model under construction. This precise fact implies in its main disadvantage, the computational complexity involved in estimating $2^p$ models.
    * In the other hand, best subset selection are prone to suffer from overfitting when $p$ is very large, thus implying in estimates highly variable and predictions with less accuracy.
<br>
<br>
2. **Forward-stepwise selection:** starts with the null model $M_0$ and sequentially increases the number of predictors, $M_1$, $M_2$, ..., $M_p$, by the inclusion of the regressor with the highest decrease in the cost function. Then, the best model $M^*$ is chosen from validation or cross-validation procedures.
    * Advantage with respect to best subset selection: computationally more feasible.
    * Disadvantage with respect to best subset selection: higher variance, since its search is constrained to only a subset of all possible combinations of features.
<br>
<br>
3. **Backward-stepwise selection:** starts with the full model $M_p$, sequentially decreasing the number of predictors $M_{p-1}$, ..., $M_1$, $M_0$ by the exclusion of the regressor with the highest increase in the cost function. Then, the best model $M^*$ is chosen from validation or cross-validation procedures.
    * Shares common characteristics with forward-stepwise regression, however, can only be properly implemented with $N > p$.
<br>
<br>
4. **Hybrid approach:** a hybrid approach also starts with the null model $M_0$ and sequentially increases the number of predictors, as forward-stepwise regression, but may also remove regressors that does not contribute anymore to the fitting, as backward-stepwise regression.

In a practical point of view, all of those exaustive methods are computationally expensive. But there are some interesting developed alternatives such as [RFE](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html) and [RFECV](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFECV.html) from sklearn. **RFE** stands for "Recursive Features Elimination", and implements a version of backward-stepwise selection. Given an initialized estimator, at each step a predefined number of the least relevant features (given by the parameter "step") are dropped, where the relevance is assessed through some feature importances attribute of the estimator (coefficient of linear models, feature importances of tree-based methods, etc.). As it was developed by sklearn, a predefined number of features to select can also be initialized (default selects half of features). **RFECV** is similar to RFE but has no initialization parameter for the number of features to be selected. Instead, the number of features is defined according to the optimization of some performance metric that is calculated using K-folds cross-validation. Consequently, at each step the least important features are dropped, and from the final collection of models where each has a different number of features the best model is chosen through cross-validation.

Another implementation of an exaustive method provided by sklearn is the class [SequentialFeatureSelector](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html). Depending on the "direction" initialization parameter, a version of forward-stepwise selection or a version of backward-stepwise selection can be implemented. As an estimator is defined in the initialization together with a performance metric, K-folds CV is used to add or to drop the most promising feature given the current set of selected features. The process continues until the predefined number of features to select has been reached (half of complete set of feature is the default). Note that the best number of features is another parameter that can be optimized by iterating over different possible model sizes.

This [article](https://towardsdatascience.com/feature-selection-for-machine-learning-3-categories-and-12-methods-6a4403f86543) describes exaustive methods as "wrapper methods", and presents some additional alternatives such as [permutation importance](https://eli5.readthedocs.io/en/latest/) and [Boruta](https://pypi.org/project/Boruta/). The last one, in particular, is another version of backward-stepwise selection. A final interesting implementation of exaustive methods is [mRMR](https://pypi.org/project/pymrmr/), which stands for "maximum relevance minimum redundancy".

**Further notes**

Maybe the most important aspect to have in mind regarding features selection is the appropriate use of **validation procedures** while selecting the most promising input variables among the complete collection of variables. This great [post](https://www.alexejgossmann.com/Freedmans_paradox/) from Alexej Gossmann presents a Monte Carlo simulation for illustrating the [Freedman paradox](https://en.wikipedia.org/wiki/Freedman%27s_paradox). The exercise shows how input variables can be pointed as relevant, even though no structural relationship exists between inputs and output, *when the same data used for selecting variables is used for training a model that have the selected variables as inputs*. What the blog post shows is that when doing so the spurious selected variables mistakenly appear to be relevant for data modeling.
<br>
<br>
Consequently, whenever the output variable is used for selecting features - supervised learning selection, exaustive methods and analytical methods evaluating the correlation between inputs and the output - it is necessary to apply validation procedures similar to those used for the definition of hyper-parameters (K-folds cross validation or the use of a validation set). By the way, implementations from sklearn, such as *RFECV* and *SequentialFeatureSelector*, already make use of K-folds CV while selecting features.

The above discussion highlights the main advantage of **analytical methods**: since we are generally not using the outcome variable for screening among inputs (apart from methods that correlate inputs and the output), we can make use of the entire training data without the need of assuming strong hypotheses. Such methods, including the correlation between inputs and the output, usually have a small computational complexity, requiring less memory and implying in shorter running times. At the same time, these methods are less able to detect which features are the most suited for helping the learning procedure, not only because they generally do not relate inputs and the output, but also as a consequence of the fact that features are not interacted with each other during the assessment. Therefore, *analytical methods are great for complementing the [early selection of features](#early_selection)<a href='#early_selection'></a>, helping to keep only highly variable, little redundant features*.
<br>
<br>
**Exaustive methods**, in their turn, are computationally expensive, but allows the identification of the most relevant features and also the definition of the best length for this collection. Not only time and memory are used extensively with these methods, but also code gets more complex, as validation procedures need to be implemented so more reliable results are obtained. This is specially an issue when hyper-parameters should be defined, which also requires validation procedures for adequate choices. Therefore, *exaustive methods are more appropriate for contexts where performance is expected to be optimized*. During [initial developments](#approaches)<a href='#approaches'></a> or for data science tests, exaustive methods may not be the best choice for dimensionality reduction.
<br>
<br>
Differently from exaustive methods, **supervised learning selection** does not explicitly define the best length for the collection of selected features. Instead, it takes all features at the same time and requires the assumption of some threshold, such as zero, for the feature importance in order to filter the most relevant variables . This simplifies the procedure and saves some running time, however, the need for validation procedures is still an issue for this method. Therefore, *supervised learning selection is a compromise between the two methods from above, since it provides a more robust selection than that implied by analytical methods, but it is less computationally expensive than exaustive methods*.
<br>
<br>
Finally, it is important to mention how regularization and shrinkage methods work as [embedded methods](https://towardsdatascience.com/feature-selection-for-machine-learning-3-categories-and-12-methods-6a4403f86543) for features selection. In fact, regularization is the base for supervised learning selection, but can also represents a **final selection** implemented at the same time as the model is fitted to the data. *Irrespective of which methods are adopted for features selection, it is advisable to choose learning algorithms that have some sort of regularization, mainly because this prevents overfitting and improves (reliable) model performance*.

**Suggestions of approach**

Once several distinct methods have been presented, it is possible to suggest distinct approaches for selecting features. In another Jupyter notebook, empirical tests will evaluate each one of the following methods at a time:
* Variance thresholding.
* Correlation thresholding.
* Supervised learning selection (using a linear estimator).
* RFE.
* RFECV.
* Sequential selection (both forward and backward-stepwise selection).
* Random selection (for each model size, a random set of features is selected; then, the best model is defined).

Another approach is to combine two different classes of methods. The most promising strategy is to first apply an analytical method (variance or correlation selection) and then apply a more robust method, such as supervised learning selection and or any of the exaustive methods. More specifically, the empirical tests will assess, in addition to the single methods mentioned above, the following combinations of methods:
* Variance or correlation thresholding and supervised learning selection.
* Variance or correlation thresholding and RFE.
* Variance or correlation thresholding and RFECV.
* Variance or correlation thresholding and sequential selection (forward or backward-stepwise selection).
* Variance or correlation thresholding and random selection.

Note that it is possible to apply both supervised learning selection and an exaustive method after variance/correlation thresholding. It is also worth notice that after each one of these approaches a further selection of features may take place as some sort of regularization is implemented during model training.

Finally, this [article](https://towardsdatascience.com/4-part-practical-study-guide-to-sklearn-feature-selection-b959a28d9ef7) suggests another sequence of features selection methods (variance thresholding, correlation thresholding, RFECV), while this [post](https://towardsdatascience.com/superior-feature-selection-by-combining-multiple-models-607002c1a324) brings a quite interesting approach: distinct methods are applied, so each feature has distinct possible alternatives under which they are selected or not. Only features selected at least $K$ times are finally kept, or only the $K$ features with the highest frequency of selection.

**Conclusion**

Features selection is very important for achieving the right balance between model performance and complexity. Since there are multiple relevant alternatives to adopt, understanding their differences, pros and cons is crucial to define the most adequate approach for a given empirical context. The choice of the best method depends ultimately on the complexity of the learning task, the initial number of available features and the requirements from the application. Even so, the following pipeline seems adequate for most scenarios: early selection of features, variance/correlation thresholding, and supervised learning selection or exaustive methods (depending on the volume of data).

**References**

[Feature Selection — Exhaustive vs. Cherry-Picked](https://towardsdatascience.com/feature-selection-exhaustive-vs-cherry-picked-7125c50e7ccf).
<br>
[Machine Learning Tutorial – Feature Engineering and Feature Selection For Beginners](https://www.freecodecamp.org/news/feature-engineering-and-feature-selection-for-beginners/amp/).
<br>
[Practical Sklearn Feature Selection in 3 Stages](https://towardsdatascience.com/4-part-practical-study-guide-to-sklearn-feature-selection-b959a28d9ef7).
<br>
[Feature Selection: How to Throw Away 95% of Your Data and Get 95% Accuracy](https://towardsdatascience.com/feature-selection-how-to-throw-away-95-of-your-data-and-get-95-accuracy-ad41ca016877).
<br>
[Feature Selection: How to Throw Away 95% of Your Data and Get 95% Accuracy
](https://towardsdatascience.com/feature-selection-for-machine-learning-3-categories-and-12-methods-6a4403f86543).
<br>
[Superior Feature Selection by Combining Multiple Models](https://towardsdatascience.com/superior-feature-selection-by-combining-multiple-models-607002c1a324).
<br>
[The Elements of Statistical Learning](https://www.amazon.com.br/Elements-Statistical-Learning-Inference-Prediction/dp/0387848576/).
<br>
[Freedman's paradox](https://www.alexejgossmann.com/Freedmans_paradox/).