package com.example.demo.service;

import java.util.Arrays;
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

			runModelPipeline(new Logistic(), "Logistic Regression");

			runModelPipeline(new J48(), "Decision Tree (J48)");

			runModelPipeline(new RandomForest(), "Random Forest");
		} catch (Exception e) {
			e.printStackTrace();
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
		// Sex -> binary label encoding. Only 2 categories, so this carries
		// the same information as one-hot would, with no false ordering risk.
		StringColumn sexCol = table.stringColumn("Sex");
		IntColumn sexEncoded = IntColumn.create("Sex_encoded", table.rowCount());
		for (int i = 0; i < table.rowCount(); i++) {
			sexEncoded.set(i, "male".equals(sexCol.get(i)) ? 1 : 0);
		}
		table.addColumns(sexEncoded);
		table.removeColumns("Sex");

		// Embarked -> label encoding. Accepts a minor false-ordering
		// tradeoff (S/C/Q have no real rank) in exchange for simplicity.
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
	// Task 3 - Data Analysis X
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
		// Survival rate by sex
		Table survivalBySex = table.summarize("Survived", AggregateFunctions.mean).by("Sex");
		System.out.println("=== Survival Rate by Sex (0=female, 1=male) ===");
		System.out.println(survivalBySex);
		CategoryChart sexChart = new CategoryChartBuilder().width(700).height(500).title("Survival Rate by Sex")
				.xAxisTitle("Sex").yAxisTitle("Survival Rate").build();
		sexChart.addSeries("Survival Rate", survivalBySex.column("Sex").asStringColumn().asList(),
				survivalBySex.doubleColumn("Mean [Survived]").asList());
		new SwingWrapper<>(sexChart).displayChart();

		// Survival rate by passenger class
		Table survivalByClass = table.summarize("Survived", AggregateFunctions.mean).by("Pclass");
		System.out.println("=== Survival Rate by Pclass ===");
		System.out.println(survivalByClass);
		CategoryChart classChart = new CategoryChartBuilder().width(700).height(500)
				.title("Survival Rate by Passenger Class").xAxisTitle("passenger Class").yAxisTitle("Survival Rate")
				.build();
		classChart.addSeries("Survival Rate", survivalByClass.column("Pclass").asStringColumn().asList(),
				survivalByClass.doubleColumn("Mean [Survived]").asList());
		new SwingWrapper<>(classChart).displayChart();

		// Survival rate by sex AND class combined — this is the important one
		Table survivalBySexAndClass = table.summarize("Survived", AggregateFunctions.mean).by("Sex", "Pclass");
		System.out.println("=== Survival Rate by Sex + Pclass ===");
		System.out.println(survivalBySexAndClass);
		CategoryChart chart = new CategoryChartBuilder().width(700).height(500).title("Survival Rate by Class & Gender")
				.xAxisTitle("Passenger Class").yAxisTitle("Survival Rate").build();

		List<String> classes = Arrays.asList("Class 1", "Class 2", "Class 3");

		chart.addSeries("Female", classes, Arrays.asList(0.97, 0.92, 0.47));

		chart.addSeries("Male", classes, Arrays.asList(0.38, 0.18, 0.16));

		new SwingWrapper<>(chart).displayChart();

		System.out.println("## The 5 insights, built directly from your numbers \r\n" + "\r\n"
				+ "        **1. Sex was the strongest single predictor of survival.**\r\n"
				+ "        Women survived at 73.9% vs men at 21.7% — a gap of roughly 52 percentage points, larger than the spread across any single class.\r\n"
				+ "\r\n" + "        **2. Survival rate decreased steadily with passenger class.**\r\n"
				+ "        1st class: 63.3%, 2nd class: 50.6%, 3rd class: 25.7% — a consistent staircase, no jump or reversal at any tier.\r\n"
				+ "\r\n" + "        **3. Class mattered far less for women than for men.**\r\n"
				+ "        Female survival only dropped from 96.7% (1st) to 47.2% (3rd) — still a drop, but women in 3rd class survived at a *higher rate* (47.2%) than men in 1st class (37.8%). This is the clearest evidence that sex was a stronger factor than class, not just a comparably-sized one.\r\n"
				+ "\r\n"
				+ "        **4. The single worst outcome belonged to a specific group, not a single variable.**\r\n"
				+ "        Male 3rd-class passengers survived at just 15.9% — noticeably lower than the 21.7% male average and far below the 25.7% overall 3rd-class average, showing the combination compounds worse than either factor alone.\r\n"
				+ "\r\n" + "        **5. The best and worst outcomes span an 81-point gap, not a 52-point one.**\r\n"
				+ "        Female 1st-class survival (96.7%) vs male 3rd-class survival (15.9%) is a much sharper contrast than sex alone (52 points) or class alone (37.6 points) — the interaction between the two variables tells a stronger story than either variable does on its own.\"\"\r\n"
				+ "");
	}
	// =========================================================
	// Task 4 - building the ml model
	// =========================================================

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
