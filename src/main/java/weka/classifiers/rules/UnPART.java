/*
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

/*
 *    PART.java
 *    Copyright (C) 1999-2012 University of Waikato, Hamilton, New Zealand
 *
 */

package weka.classifiers.rules;

import java.util.Collections;
import java.util.Enumeration;
import java.util.Vector;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.rules.unpart.MakeUnPARTDecList;
import weka.classifiers.trees.j48.C45ModelSelection;
import weka.classifiers.trees.j48.ModelSelection;
import weka.core.AdditionalMeasureProducer;
import weka.core.Capabilities;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.Option;
import weka.core.OptionHandler;
import weka.core.RevisionUtils;
import weka.core.Summarizable;
import weka.core.TechnicalInformation;
import weka.core.TechnicalInformation.Field;
import weka.core.TechnicalInformation.Type;
import weka.core.TechnicalInformationHandler;
import weka.core.Utils;
import weka.core.WeightedInstancesHandler;
import weka.core.Capabilities.Capability;

/**
 * <!-- globalinfo-start --> Class for generating an UnPART decision list. Uses
 * separate-and-conquer. Builds a fully developed C4.5 decision tree in each iteration
 * and makes the "best" leaf into a rule.<br/>
 * <br/>
 * For more information, see:<br/>
 * <br/>
 * Igor Ibarguren and Jes�s M. P�rez and Javier Muguerza and Ibai Gurrutxaga and Olatz Arbelaitz:
 * UnPART: PART without the 'partial' condition of it.
 * Submitted to Information Sciences,
 * 2017.
 * <p/>
 * <!-- globalinfo-end -->
 *
 * <!-- technical-bibtex-start --> BibTeX:
 *
 * <pre>
 * &#64;article{Iba-17b,
 * Title                    = {UnPART: PART without the 'partial' condition of it},
 * Author                   = {Igor Ibarguren and Jes\'us M. P\'erez and Javier Muguerza and Ibai Gurrutxaga and Olatz Arbelaitz},
 * Journal                  = {Submitted to Information Sciences},
 * Year                     = {2017}
 * }
 *
 * </pre>
 * <p/>
 * <!-- technical-bibtex-end -->
 *
 * <!-- options-start --> Valid options are:
 * <p/>
 *
 * <pre>
 * -C &lt;pruning confidence&gt;
 *  Set confidence threshold for pruning.
 *  (default 0.25)
 * </pre>
 *
 * <pre>
 * -M &lt;minimum number of objects&gt;
 *  Set minimum number of objects per leaf.
 *  (default 2)
 * </pre>
 *
 *
 * <pre>
 * -Q &lt;seed&gt;
 *  Seed for random data shuffling (default 1).
 * </pre>
 *
 * <!-- options-end -->
 *
 * @author Igor Ibarguren (igor.ibarguren@ehu.eus)
 * @version $Revision: 2 $
 */
public class UnPART extends AbstractClassifier implements OptionHandler,
        WeightedInstancesHandler, Summarizable, AdditionalMeasureProducer,
        TechnicalInformationHandler {

    /** for serialization */
    static final long serialVersionUID = 8121455039782598361L;

    /** The decision list */
    private MakeUnPARTDecList m_root;

    /** Confidence level */
    private float m_CF = 0.25f;

    /** Minimum number of objects */
    private int m_minNumObj = 2;

    /** Generate pruned list? */
    private final boolean m_pruned = true;

    /** Generate collapsed list? */
    private final boolean m_collapsed = true;

    /** The seed for random number generation. */
    private int m_Seed = 1;

    /** Do not relocate split point to actual data value */
    private final boolean m_doNotMakeSplitPointActualValue  = false;

    private final boolean m_useMDLcorrection = true;

    /**
     * Returns a string describing classifier
     *
     * @return a description suitable for displaying in the explorer/experimenter
     *         gui
     */
    public String globalInfo() {

        return "Class for generating an UnPART decision list. Uses "
                + "separate-and-conquer. Builds a fully developed C4.5 decision tree "
                + "in each iteration and makes the \"best\" leaf into a rule.\n\n"
                + "For more information, see:\n\n" + getTechnicalInformation().toString();
    }

    /**
     * Returns an instance of a TechnicalInformation object, containing detailed
     * information about the technical background of this class, e.g., paper
     * reference or book this class is based on.
     *
     * @return the technical information about this class
     */
    @Override
    public TechnicalInformation getTechnicalInformation() {
        TechnicalInformation result;

        result = new TechnicalInformation(Type.ARTICLE);
        result.setValue(Field.AUTHOR, "Igor Ibarguren and Jesús M. Pérez and Javier Muguerza and Ibai Gurrutxaga and Olatz Arbelaitz");
        result.setValue(Field.TITLE,
                "UnPART: PART without the 'partial' condition of it");
        result.setValue(Field.JOURNAL,
                "Submitted to Information Sciences");
        result.setValue(Field.YEAR, "2017");
        result.setValue(Field.URL,
                "http://www.aldapa.eus/res/weka-upart/");

        return result;
    }

    /**
     * Returns default capabilities of the classifier.
     *
     * @return the capabilities of this classifier
     */
    @Override
    public Capabilities getCapabilities() {
        Capabilities result;

        result = new Capabilities(this);
        result.disableAll();
        // attributes
        result.enable(Capability.NOMINAL_ATTRIBUTES);
        result.enable(Capability.NUMERIC_ATTRIBUTES);
        result.enable(Capability.DATE_ATTRIBUTES);
        result.enable(Capability.MISSING_VALUES);

        // class
        result.enable(Capability.NOMINAL_CLASS);
        result.enable(Capability.MISSING_CLASS_VALUES);

        // instances
        result.setMinimumNumberInstances(0);

        return result;
    }

    /**
     * Generates the classifier.
     *
     * @param instances the data to train with
     * @throws Exception if classifier can't be built successfully
     */
    @Override
    public void buildClassifier(Instances instances) throws Exception {

        // can classifier handle the data?
        getCapabilities().testWithFail(instances);

        // remove instances with missing class
        instances = new Instances(instances);
        instances.deleteWithMissingClass();

        ModelSelection modSelection;


        modSelection = new C45ModelSelection(m_minNumObj, instances,
                m_useMDLcorrection, m_doNotMakeSplitPointActualValue);

        m_root = new MakeUnPARTDecList(modSelection, m_CF, m_minNumObj,m_collapsed,m_pruned);



        m_root.buildClassifier(instances);
    }

    /**
     * Classifies an instance.
     *
     * @param instance the instance to classify
     * @return the classification
     * @throws Exception if instance can't be classified successfully
     */
    @Override
    public double classifyInstance(Instance instance) throws Exception {

        System.out.println("classifyInstance");
        return m_root.classifyInstance(instance);
    }

    /**
     * Returns class probabilities for an instance.
     *
     * @param instance the instance to get the distribution for
     * @return the class probabilities
     * @throws Exception if the distribution can't be computed successfully
     */
    @Override
    public final double[] distributionForInstance(Instance instance)
            throws Exception {

        return m_root.distributionForInstance(instance);
    }

    /**
     * Returns an enumeration describing the available options.
     *
     * Valid options are:
     * <p>
     *
     * -C confidence <br>
     * Set confidence threshold for pruning. (Default: 0.25)
     * <p>
     *
     * -M number <br>
     * Set minimum number of instances per leaf. (Default: 2)
     * <p>
     *
     * -R <br>
     * Use reduced error pruning.
     * <p>
     *
     * -N number <br>
     * Set number of folds for reduced error pruning. One fold is used as the
     * pruning set. (Default: 3)
     * <p>
     *
     * -B <br>
     * Use binary splits for nominal attributes.
     * <p>
     *
     * -U <br>
     * Generate unpruned decision list.
     * <p>
     *
     * -Q <br>
     * The seed for reduced-error pruning.
     * <p>
     *
     * @return an enumeration of all the available options.
     */
    @Override
    public Enumeration<Option> listOptions() {

        Vector<Option> newVector = new Vector<Option>(8);

        newVector.addElement(new Option("\tSet confidence threshold for pruning.\n"
                + "\t(default 0.25)", "C", 1, "-C <pruning confidence>"));
        newVector.addElement(new Option(
                "\tSet minimum number of objects per leaf.\n" + "\t(default 2)", "M", 1,
                "-M <minimum number of objects>"));

        newVector.addElement(new Option(
                "\tSeed for random data shuffling (default 1).", "Q", 1, "-Q <seed>"));

        newVector.addAll(Collections.list(super.listOptions()));

        return newVector.elements();
    }

    /**
     * Parses a given list of options.
     * <p/>
     *
     * <!-- options-start --> Valid options are:
     * <p/>
     *
     * <pre>
     * -C &lt;pruning confidence&gt;
     *  Set confidence threshold for pruning.
     *  (default 0.25)
     * </pre>
     *
     * <pre>
     * -M &lt;minimum number of objects&gt;
     *  Set minimum number of objects per leaf.
     *  (default 2)
     * </pre>
     *
     * <pre>
     * -Q &lt;seed&gt;
     *  Seed for random data shuffling (default 1).
     * </pre>
     *
     * <!-- options-end -->
     *
     * @param options the list of options as an array of strings
     * @throws Exception if an option is not supported
     */
    @Override
    public void setOptions(String[] options) throws Exception {



        String confidenceString = Utils.getOption('C', options);

        if (confidenceString.length() != 0) {
                m_CF = (new Float(confidenceString)).floatValue();
                if ((m_CF <= 0) || (m_CF >= 1)) {
                    throw new Exception(
                            "CF has to be greater than zero and smaller than one!");
                }
        } else {
            m_CF = 0.25f;
        }

        // Other options
        String minNumString = Utils.getOption('M', options);
        if (minNumString.length() != 0) {
            m_minNumObj = Integer.parseInt(minNumString);
        } else {
            m_minNumObj = 2;
        }
        String seedString = Utils.getOption('Q', options);
        if (seedString.length() != 0) {
            m_Seed = Integer.parseInt(seedString);
        } else {
            m_Seed = 1;
        }

        super.setOptions(options);
    }

    /**
     * Gets the current settings of the Classifier.
     *
     * @return an array of strings suitable for passing to setOptions
     */
    @Override
    public String[] getOptions() {

        Vector<String> options = new Vector<String>(13);


        options.add("-M");
        options.add("" + m_minNumObj);

        options.add("-Q");
        options.add("" + m_Seed);

        Collections.addAll(options, super.getOptions());

        return options.toArray(new String[0]);
    }

    /**
     * Returns a description of the classifier
     *
     * @return a string representation of the classifier
     */
    @Override
    public String toString() {

        if (m_root == null) {
            return "No classifier built";
        }
        return "UnPART decision list\n------------------\n\n" + m_root.toString();
    }

    /**
     * Returns a superconcise version of the model
     *
     * @return a concise version of the model
     */
    @Override
    public String toSummaryString() {

        return "Number of rules: " + m_root.numRules() + "\n";
    }

    /**
     * Return the number of rules.
     *
     * @return the number of rules
     */
    public double measureNumRules() {
        return m_root.numRules();
    }

    /**
     * Returns an enumeration of the additional measure names
     *
     * @return an enumeration of the measure names
     */

    /**
     * Returns the number of leaves
     * (Added for compatibility reasons)
     *
     * @return the number of leaves
     */
    public double measureNumLeaves() {
        return m_root.numRules();
    }

    /**
     * Returns the size of the tree (of the rules set)
     * (Added for compatibility reasons)
     *
     * @return the size of the tree
     */
    public double measureTreeSize() {
        // one rule = one node + number of its conditions
        return m_root.numRules() + m_root.numConditions(false);
    }

    /**
     * Returns the number of internal nodes
     * (those that give the explanation of the classification)
     * 
     * @return the number of internal nodes
     */
    public double measureNumInnerNodes() {
  	  return m_root.numConditions(false);
    }

    /**
     * Returns the average length of the explanation of the classification
     * (as the average length of all the branches from root to leaf)
     *
     * @return the average length of the explanation
     */
    public double measureExplanationLength() {
        return m_root.averageBranchesLength(false);
    }

    /**
     * Returns the weighted length of the explanation of the classification
     * (as the average length of all the branches from root to leaf)
     * taking into account the proportion of instances fallen into each leaf
     *
     * @return the weighted length of the explanation
     */
    public double measureWeightedExplanationLength() {
        return m_root.averageBranchesLength(true);
    }
    @Override
    public Enumeration<String> enumerateMeasures() {
        Vector<String> newVector = new Vector<String>(6);
        newVector.addElement("measureNumRules");
        newVector.addElement("measureNumLeaves");
        newVector.addElement("measureTreeSize");
        newVector.addElement("measureNumInnerNodes");
        newVector.addElement("measureExplanationLength");
        newVector.addElement("measureWeightedExplanationLength");
        return newVector.elements();
    }

    /**
     * Returns the value of the named measure
     *
     * @param additionalMeasureName the name of the measure to query for its value
     * @return the value of the named measure
     * @throws IllegalArgumentException if the named measure is not supported
     */
    @Override
    public double getMeasure(String additionalMeasureName) {
    	if (additionalMeasureName.compareToIgnoreCase("measureNumRules") == 0) {
    		return measureNumRules();
    	} else if (additionalMeasureName.compareToIgnoreCase("measureNumLeaves") == 0) {
    		// Added for compatibility reasons
    		return measureNumLeaves();
    	} else if (additionalMeasureName.compareToIgnoreCase("measureTreeSize") == 0) {
    		return measureTreeSize();
    	} else if (additionalMeasureName.compareToIgnoreCase("measureNumInnerNodes") == 0) {
    		return measureNumInnerNodes();
    	} else if (additionalMeasureName.compareToIgnoreCase("measureExplanationLength") == 0) {
    		return measureExplanationLength();
    	} else if (additionalMeasureName.compareToIgnoreCase("measureWeightedExplanationLength") == 0) {
    		return measureWeightedExplanationLength();
    	} else {
    		throw new IllegalArgumentException(additionalMeasureName
    				+ " not supported (PART)");
    	}
    }

    /**
     * Returns the tip text for this property
     *
     * @return tip text for this property suitable for displaying in the
     *         explorer/experimenter gui
     */
    public String confidenceFactorTipText() {
        return "The confidence factor used for pruning (smaller values incur "
                + "more pruning).";
    }

    /**
     * Get the value of CF.
     *
     * @return Value of CF.
     */
    public float getConfidenceFactor() {

        return m_CF;
    }

    /**
     * Set the value of CF.
     *
     * @param v Value to assign to CF.
     */
    public void setConfidenceFactor(float v) {

        m_CF = v;
    }

    /**
     * Returns the tip text for this property
     *
     * @return tip text for this property suitable for displaying in the
     *         explorer/experimenter gui
     */
    public String minNumObjTipText() {
        return "The minimum number of instances per rule.";
    }

    /**
     * Get the value of minNumObj.
     *
     * @return Value of minNumObj.
     */
    public int getMinNumObj() {

        return m_minNumObj;
    }

    /**
     * Set the value of minNumObj.
     *
     * @param v Value to assign to minNumObj.
     */
    public void setMinNumObj(int v) {
        m_minNumObj = v;
    }

    /**
     * Returns the tip text for this property
     *
     * @return tip text for this property suitable for displaying in the
     *         explorer/experimenter gui
     */
    public String seedTipText() {
        return "The seed used for randomizing the data "
                + "when reduced-error pruning is used.";
    }

    /**
     * Get the value of Seed.
     *
     * @return Value of Seed.
     */
    public int getSeed() {

        return m_Seed;
    }

    /**
     * Set the value of Seed.
     *
     * @param newSeed Value to assign to Seed.
     */
    public void setSeed(int newSeed) {
        m_Seed = newSeed;
    }

    /**
     * Returns the revision string.
     *
     * @return the revision
     */
    @Override
    public String getRevision() {
        return RevisionUtils.extract("$Revision: 2 $");
    }

    /**
     * Main method for testing this class.
     *
     * @param argv command line options
     */
    public static void main(String[] argv) {
        runClassifier(new UnPART(), argv);
    }
}