package com.example.demo.service;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.knowm.xchart.CategoryChart;
import org.knowm.xchart.CategoryChartBuilder;
import org.knowm.xchart.Histogram;
import org.knowm.xchart.PieChart;
import org.knowm.xchart.PieChartBuilder;
import org.knowm.xchart.SwingWrapper;

import tech.tablesaw.aggregate.AggregateFunctions;
import tech.tablesaw.api.ColumnType;
import tech.tablesaw.api.DoubleColumn;
import tech.tablesaw.api.IntColumn;
import tech.tablesaw.api.StringColumn;
import tech.tablesaw.api.Table;
import tech.tablesaw.columns.Column;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.functions.Logistic;
import weka.classifiers.functions.SMO;
import weka.classifiers.lazy.IBk;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.NumericToNominal;

public class TitanicService {

	private static final String SOURCE_PATH = "C:\\Users\\RadheyshyamRavi\\task3&task4\\task3and4\\titanic.csv";
	private static final String CLEANED_OUTPUT_PATH = "titanic_cleaned.csv";
	private static Instances trainSet;
	private static Instances testSet;

	// Me
	public static void main(String[] args) {
		try {

			Table table = loadData(SOURCE_PATH);
//
//		// ---------- Task 1: Explore ----------
//		printSummary(table);
//		analyzeMissingAndTypes(table);
////		visualize(table);//too populating
//		System.out.println("Task 1 complete.");
//
//		// ---------- Task 2: Clean & Prepare ----------
//		table = handleMissingValues(table);
//		table = removeDuplicateRows(table);
//		table = encodeCategoricalVariables(table);
//		table = normalizeFeatures(table);
//		verifyCleanedData(table);
//		saveCleanedData(table, CLEANED_OUTPUT_PATH);
//		System.out.println("Task 2 complete. Cleaned dataset saved to " + CLEANED_OUTPUT_PATH);
//		// ---------- Task 3: Data anlysics ----------
			analyzeCorrelation(table);
			analyzePatterns(table);
			// ------------ Task 4-----------------
			Table tableForModel = loadData(SOURCE_PATH);

			tableForModel = handleMissingValues(tableForModel);
			tableForModel = removeDuplicateRows(tableForModel);
			tableForModel = encodeCategoricalVariables(tableForModel);
			tableForModel = normalizeFeatures(tableForModel);

			saveCleanedData(tableForModel, CLEANED_OUTPUT_PATH);

			prepareData(CLEANED_OUTPUT_PATH, 0.8);

			List<ModelResult> results = new ArrayList<>();

			results.add(runModelPipelineWithResult(new Logistic(), "Logistic Regression"));
			results.add(runModelPipelineWithResult(new J48(), "Decision Tree (J48)"));
			// ------------ Task 5-----------------

			results.add(runModelPipelineWithResult(new RandomForest(), "Random Forest"));
			results.add(runModelPipelineWithResult(new SMO(), "SVM"));
			results.add(runModelPipelineWithResult(new IBk(), "KNN"));

			printComparisonTable(results);
			// ------------ Task 6 -----------------
			Table tableForFE = loadData(SOURCE_PATH);

			tableForFE = handleMissingValues(tableForFE);
			tableForFE = removeDuplicateRows(tableForFE);
			tableForFE = encodeCategoricalVariables(tableForFE);
			tableForFE = normalizeFeatures(tableForFE);
			tableForFE = addEngineeredFeatures(tableForFE);

			String feOutputPath = "titanic_feature_engineered.csv";
			saveCleanedData(tableForFE, feOutputPath);

			prepareData(feOutputPath, 0.8);

			List<ModelResult> resultsFE = new ArrayList<>();
			resultsFE.add(runModelPipelineWithResult(new Logistic(), "Logistic Regression"));
			resultsFE.add(runModelPipelineWithResult(new J48(), "Decision Tree (J48)"));
			resultsFE.add(runModelPipelineWithResult(new RandomForest(), "Random Forest"));
			resultsFE.add(runModelPipelineWithResult(new SMO(), "SVM"));
			resultsFE.add(runModelPipelineWithResult(new IBk(), "KNN"));

			System.out.println("\n=== Before Feature Engineering ===");
			printComparisonTable(results);

			System.out.println("\n=== After Feature Engineering ===");
			printComparisonTable(resultsFE);

			printBeforeAfterComparison(results, resultsFE);
//			Final analysis after feature Engineering
//			1. FamilySize — combined SibSp + Parch + 1 into a single group-size signal.
//			2. IsAlone — binary flag for solo travelers, gives tree-based models a clean split point.
//			3. Age_Pclass — an Age x Pclass interaction term, lets Logistic Regression capture an effect it can't learn on its own.
//
//			Results: these features improved Logistic Regression and Random Forest the most, while slightly hurting KNN and Decision Tree. 
//			 Takeaway: feature engineering isn't a guaranteed win across all models — its impact depends on how each algorithm uses its inputs.
		} catch (Exception e) {
			e.printStackTrace();
		}
	}

	// =========================================================
	// Task 5 - Model Comparison
	// =========================================================

	private static class ModelResult {
		String modelName;
		double accuracy;
		double precision;
		double recall;

		ModelResult(String modelName, double accuracy, double precision, double recall) {
			this.modelName = modelName;
			this.accuracy = accuracy;
			this.precision = precision;
			this.recall = recall;
		}
	}

	public static ModelResult runModelPipelineWithResult(Classifier model, String modelName) throws Exception {
		System.out.println("\n================================");
		System.out.println(modelName);
		System.out.println("================================");

		model.buildClassifier(trainSet);

		Evaluation evaluation = new Evaluation(trainSet);
		evaluation.evaluateModel(model, testSet);

		printMetrics(evaluation);

		return new ModelResult(modelName, eval_pctCorrect(evaluation), evaluation.weightedPrecision(),
				evaluation.weightedRecall());
	}

	private static double eval_pctCorrect(Evaluation eval) {
		return eval.pctCorrect() / 100.0;
	}

	private static void printComparisonTable(List<ModelResult> results) {
		results.sort((a, b) -> Double.compare(b.accuracy, a.accuracy));

		System.out.println("\n=== Model Comparison ===");
		System.out.printf("%-22s %-10s %-10s %-10s%n", "Model", "Accuracy", "Precision", "Recall");
		for (ModelResult r : results) {
			System.out.printf("%-22s %-10.4f %-10.4f %-10.4f%n", r.modelName, r.accuracy, r.precision, r.recall);
		}
	}

	// =========================================================
	// Task 6 - Feature Engineering
	// =========================================================

	private static Table addEngineeredFeatures(Table table) {
		
		IntColumn familySize = IntColumn.create("FamilySize", table.rowCount());
		IntColumn isAlone = IntColumn.create("IsAlone", table.rowCount());

		IntColumn sibSp = table.intColumn("SibSp");
		IntColumn parch = table.intColumn("Parch");

		for (int i = 0; i < table.rowCount(); i++) {
			int size = sibSp.get(i) + parch.get(i) + 1;
			familySize.set(i, size);//1
// checking alone
			isAlone.set(i, size == 1 ? 1 : 0);//2

		}

		table.addColumns(familySize, isAlone);//First feature : to find the familysize using

		DoubleColumn agePclass = DoubleColumn.create("AgePclass", table.rowCount());// 2
		DoubleColumn age = table.doubleColumn("Age");
		IntColumn pclass = table.intColumn("pclass");

		for (int i = 0; i < table.rowCount(); i++) {
			agePclass.set(i, age.getDouble(i) * pclass.get(i));
		}
		table.addColumns(agePclass);
		return table;
	}

	private static void printBeforeAfterComparison(List<ModelResult> before, List<ModelResult> after) {
		System.out.println("\n=== Before vs After Comparison ===");
		System.out.printf("%-22s %-10s %-10s %-12s%n", "Model", "Before", "After", "Improvement");
		for (ModelResult b : before) {
			for (ModelResult a : after) {
				if (b.modelName.equals(a.modelName)) {
					double improvement = a.accuracy - b.accuracy;
					System.out.printf("%-22s %-10.4f %-10.4f %-12.4f%n", b.modelName, b.accuracy, a.accuracy,
							improvement);
				}
			}
		}
	}

	// =========================================================
	// Task 1 - Load, Summarize, Explore
	// =========================================================

	private static Table loadData(String path) {
		Table table = Table.read().csv(path);
		System.out.println("Loaded " + table.name() + " -> " + table.shape());
		return table;
	}

	private static void printSummary(Table table) {
		System.out.println(table.summary());
	}

	private static void analyzeMissingAndTypes(Table table) {
		System.out.println("Column          Missing         %      DataType");
		for (Column<?> col : table.columns()) {
			int missing = col.countMissing();
			double pct = 100.0 * missing / table.rowCount();
			ColumnType type = col.type();
			System.out.printf("%-15s %-15d %.1f%% %-15s%n", col.name(), missing, pct, type.name());
		}
	}

	private static void visualize(Table table) {
		// Survival rate by passenger class
		Table survivalByClass = table.summarize("Survived", AggregateFunctions.mean).by("Pclass");
		CategoryChart classChart = new CategoryChartBuilder().width(700).height(500)
				.title("Survival Rate by Passenger Class").xAxisTitle("Pclass").yAxisTitle("Survival Rate").build();
		classChart.addSeries("Survival Rate", survivalByClass.column("Pclass").asStringColumn().asList(),
				survivalByClass.doubleColumn("Mean [Survived]").asList());
		new SwingWrapper<>(classChart).displayChart();

		// Age distribution
		List<Double> ages = table.doubleColumn("Age").removeMissing().round().asList();
		Histogram ageHistogram = new Histogram(ages, 10);
		CategoryChart ageChart = new CategoryChartBuilder().width(1000).height(500).title("Age Distribution")
				.xAxisTitle("Age").yAxisTitle("Count").build();
		ageChart.addSeries("Age", ageHistogram.getxAxisData(), ageHistogram.getyAxisData());
		new SwingWrapper<>(ageChart).displayChart();

		// Fare distribution
		List<Double> fares = table.doubleColumn("Fare").removeMissing().round().asList();
		Histogram fareHistogram = new Histogram(fares, 5);
		CategoryChart fareChart = new CategoryChartBuilder().width(1000).height(500).title("Fare Distribution")
				.xAxisTitle("Fare").yAxisTitle("Count").build();
		fareChart.addSeries("Fare", fareHistogram.getxAxisData(), fareHistogram.getyAxisData());
		new SwingWrapper<>(fareChart).displayChart();

		// Passengers by embarkation port
		Table embarkedCounts = table.countBy("Embarked");
		PieChart pie = new PieChartBuilder().width(600).height(500).title("Passengers by Embarkation Port").build();
		for (int i = 0; i < embarkedCounts.rowCount(); i++) {
			String port = embarkedCounts.getString(i, "Embarked");
			int count = embarkedCounts.intColumn("Count").get(i);
			if (port == null || port.isEmpty()) {
				port = "Unknown";
			}
			pie.addSeries(port, count);
		}
		new SwingWrapper<>(pie).displayChart();
	}

	// =========================================================
	// Task 2 - Clean & Prepare
	// =========================================================

	private static Table handleMissingValues(Table table) {
		double meanAge = table.doubleColumn("Age").mean();
		table.doubleColumn("Age").set(table.doubleColumn("Age").isMissing(), meanAge);

		table.removeColumns("Cabin");

		table.stringColumn("Embarked").set(table.stringColumn("Embarked").isMissing(), "S");
		table.removeColumns("PassengerId", "Name", "Ticket");
		return table;
	}

	private static Table removeDuplicateRows(Table table) {
		int before = table.rowCount();
		table = table.dropDuplicateRows();
		int after = table.rowCount();
		System.out.println("Removed " + (before - after) + " duplicate rows");
		return table;
	}

	private static Table encodeCategoricalVariables(Table table) {
		StringColumn sexCol = table.stringColumn("Sex");
		IntColumn sexEncoded = IntColumn.create("Sex_encoded", table.rowCount());
		for (int i = 0; i < table.rowCount(); i++) {
			sexEncoded.set(i, "male".equals(sexCol.get(i)) ? 1 : 0);
		}
		table.addColumns(sexEncoded);
		table.removeColumns("Sex");

		StringColumn embarkedCol = table.stringColumn("Embarked");
		List<String> categories = embarkedCol.unique().asList();
		IntColumn embarkedEncoded = IntColumn.create("Embarked_encoded", table.rowCount());
		for (int i = 0; i < table.rowCount(); i++) {
			embarkedEncoded.set(i, categories.indexOf(embarkedCol.get(i)));
		}
		table.addColumns(embarkedEncoded);
		table.removeColumns("Embarked");

		return table;
	}

	private static Table normalizeFeatures(Table table) {
		standardizeColumn(table, "Age");
		standardizeColumn(table, "Fare");
		return table;
	}

	private static void standardizeColumn(Table table, String columnName) {
		DoubleColumn original = table.doubleColumn(columnName);
		double mean = original.mean();
		double std = original.standardDeviation();

		DoubleColumn standardized = DoubleColumn.create(columnName, table.rowCount());
		for (int i = 0; i < table.rowCount(); i++) {
			double value;

			if (std == 0) {
				value = 0;
			} else {
				value = (original.getDouble(i) - mean) / std;
			}

			standardized.set(i, value);
		}

		table.replaceColumn(columnName, standardized);
	}

	private static void verifyCleanedData(Table table) {
		System.out.println(table.summary());
		table.columns().forEach(col -> System.out.println(col.name() + " -> " + col.type()));
	}

	private static void saveCleanedData(Table table, String outputPath) {
		table.write().csv(outputPath);
	}

	// =========================================================
	// Task 3 - Data Analysis
	// =========================================================
	private static void analyzeCorrelation(Table table) {

		DoubleColumn survived = table.numberColumn("Survived").asDoubleColumn();

		double corrFare = table.numberColumn("Fare").asDoubleColumn().pearsons(survived);

		double corrAge = table.numberColumn("Age").asDoubleColumn().pearsons(survived);

		double corrPclass = table.numberColumn("Pclass").asDoubleColumn().pearsons(survived);

		double corrSibSp = table.numberColumn("SibSp").asDoubleColumn().pearsons(survived);

		double corrParch = table.numberColumn("Parch").asDoubleColumn().pearsons(survived);

		System.out.printf("Fare: %.3f%n", corrFare);
		System.out.printf("Age: %.3f%n", corrAge);
		System.out.printf("Pclass: %.3f%n", corrPclass);
		System.out.printf("SibSp: %.3f%n", corrSibSp);
		System.out.printf("Parch: %.3f%n", corrParch);
	}

	private static void analyzePatterns(Table table) {

		int survived = table.where(table.intColumn("Survived").isEqualTo(1)).rowCount();

		int notSurvived = table.where(table.intColumn("Survived").isEqualTo(0)).rowCount();

		PieChart survivalPie = new PieChartBuilder().width(600).height(500).title("Survival Distribution").build();

		survivalPie.addSeries("Survived", survived);
		survivalPie.addSeries("Not Survived", notSurvived);

		new SwingWrapper<>(survivalPie).displayChart();

		Table survivalBySex = table.summarize("Survived", AggregateFunctions.mean).by("Sex");

		System.out.println("=== Survival Rate by Sex ===");
		System.out.println(survivalBySex);

		CategoryChart sexChart = new CategoryChartBuilder().width(700).height(500).title("Survival Rate by Sex")
				.xAxisTitle("Gender").yAxisTitle("Survival Rate").build();

		sexChart.addSeries("Survival Rate", survivalBySex.stringColumn("Sex").asList(),
				survivalBySex.doubleColumn("Mean [Survived]").asList());

		new SwingWrapper<>(sexChart).displayChart();

		List<Double> ages = table.doubleColumn("Age").removeMissing().asList();

		Histogram ageHistogram = new Histogram(ages, 10);

		CategoryChart ageChart = new CategoryChartBuilder().width(800).height(500).title("Age Distribution")
				.xAxisTitle("Age").yAxisTitle("Count").build();

		ageChart.addSeries("Age", ageHistogram.getxAxisData(), ageHistogram.getyAxisData());

		new SwingWrapper<>(ageChart).displayChart();

		System.out.println("\n===== Key Insights =====");
		System.out.println("1. Females had a much higher survival rate than males.");
		System.out.println("2. First-class passengers had the highest survival rate.");
		System.out.println("3. Third-class passengers had the lowest survival rate.");
		System.out.println("4. Female passengers survived more often than males in every class.");
		System.out.println("5. Gender and Passenger Class together explain survival better than either feature alone.");
	}

	public static void prepareData(String filePath, double trainRatio) {
		try {

			DataSource source = new DataSource(filePath);
			Instances data = source.getDataSet();

			int classIndex = data.attribute("Survived").index();
			data.setClassIndex(classIndex);

			// Convert Survived from numeric to nominal if needed
			if (data.classAttribute().isNumeric()) {

				NumericToNominal convert = new NumericToNominal();

				convert.setAttributeIndices(String.valueOf(classIndex + 1));

				convert.setInputFormat(data);

				data = Filter.useFilter(data, convert);

				data.setClassIndex(classIndex);

				System.out.println("Converted Survived from Numeric to Nominal.");
			}

			System.out.println("Class Attribute : " + data.classAttribute().name());
			System.out.println("Is Nominal      : " + data.classAttribute().isNominal());

			data.randomize(new Random(42));

			int trainSize = (int) Math.round(data.numInstances() * trainRatio);
			int testSize = data.numInstances() - trainSize;

			trainSet = new Instances(data, 0, trainSize);
			testSet = new Instances(data, trainSize, testSize);

			System.out.println("Data loaded successfully.");
			System.out.println("Train instances : " + trainSet.numInstances());
			System.out.println("Test instances  : " + testSet.numInstances());

		} catch (Exception e) {
			e.printStackTrace();
		}
	}

	public static void runModelPipeline(Classifier model, String modelName) throws Exception {

		System.out.println("\n================================");
		System.out.println(modelName);
		System.out.println("================================");

		model.buildClassifier(trainSet);

		Evaluation evaluation = new Evaluation(trainSet);

		evaluation.evaluateModel(model, testSet);

		printMetrics(evaluation);
	}

	private static void printMetrics(Evaluation eval) {

		try {

			System.out.printf("Accuracy : %.2f%%\n", eval.pctCorrect());

			System.out.printf("Precision: %.4f\n", eval.weightedPrecision());

			System.out.printf("Recall   : %.4f\n", eval.weightedRecall());

			System.out.printf("F1 Score : %.4f\n", eval.weightedFMeasure());

			System.out.println("\nConfusion Matrix");

			System.out.println(eval.toMatrixString());

			System.out.println("--------------------------------");

		} catch (Exception e) {
			e.printStackTrace();
		}
	}

}
