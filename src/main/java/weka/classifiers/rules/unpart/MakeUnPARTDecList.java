package weka.classifiers.rules.unpart;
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
 *    MakeUnPARTDecList.java
 *    Implementation is almost the same as for the regular MakePARTDecList for PART.
 *    But instead of using PART's C45PruneableDecList class that creates partial C4.5 trees,
 *    it uses a variant of the C45PruneableClassifierTree class used by J48 to build fully developed partial trees.
 *    Copyright (C) 2017 University of the Basque Country
 *
 */


        import java.io.Serializable;
        import java.util.Enumeration;
        import java.util.Vector;

        import weka.classifiers.trees.j48.ModelSelection;
        import weka.core.Capabilities;
        import weka.core.Capabilities.Capability;
        import weka.core.CapabilitiesHandler;
        import weka.core.Instance;
        import weka.core.Instances;
        import weka.core.RevisionHandler;
        import weka.core.RevisionUtils;
        import weka.core.Utils;

/**
 * Class for handling a decision list.
 *
 * @author Igor Ibarguren (igor.ibarguren@ehu.eus)
 * @version $Revision: 11006 $
 */
public class MakeUnPARTDecList implements Serializable, CapabilitiesHandler,
        RevisionHandler {

    /** for serialization */
    private static final long serialVersionUID = -1427481323245079123L;

    /** Vector storing the rules. */
    private Vector<C45PruneableClassifierTree> theRules;

    /** The confidence for C45-type pruning. */
    private double CF = 0.25f;

    /** Minimum number of objects */
    private final int minNumObj;

    /** The model selection method. */
    private final ModelSelection toSelectModeL;



    /** The seed for random number generation. */
    private boolean m_pruneTree;
    private boolean m_collapseTree;


    /**
     * Constructor for dec list pruned using C4.5 pruning.
     */
    public MakeUnPARTDecList(ModelSelection toSelectLocModel, double cf, int minNum, boolean collapseTree, boolean pruneTree) {

        toSelectModeL = toSelectLocModel;
        CF = cf;
        minNumObj = minNum;
        m_collapseTree = collapseTree;
        m_pruneTree = pruneTree;
    }


    /**
     * Returns default capabilities of the classifier.
     *
     * @return the capabilities of this classifier
     */
    @Override
    public Capabilities getCapabilities() {
        Capabilities result = new Capabilities(this);
        result.disableAll();

        // attributes
        result.enable(Capability.NOMINAL_ATTRIBUTES);
        result.enable(Capability.NUMERIC_ATTRIBUTES);
        result.enable(Capability.DATE_ATTRIBUTES);
        result.enable(Capability.MISSING_VALUES);

        // class
        result.enable(Capability.NOMINAL_CLASS);
        result.enable(Capability.MISSING_CLASS_VALUES);

        return result;
    }

    /**
     * Builds dec list.
     *
     * @exception Exception if dec list can't be built successfully
     */
    public void buildClassifier(Instances data) throws Exception {

        // can classifier handle the data?
        getCapabilities().testWithFail(data);

        // remove instances with missing class
        data = new Instances(data);
        data.deleteWithMissingClass();

        C45PruneableClassifierTree currentRule;
        double currentWeight;
        Instances oldGrowData, newGrowData, oldPruneData, newPruneData;
        theRules = new Vector<C45PruneableClassifierTree>();

            oldGrowData = data;
            oldPruneData = null;


        while (Utils.gr(oldGrowData.numInstances(), 0)) {


            currentRule = new C45PruneableClassifierTree(toSelectModeL, m_pruneTree,(float)CF, true,true,m_collapseTree,minNumObj);
            currentRule.buildClassifier(oldGrowData);
            //System.out.println(currentRule.dumpTree());
            currentRule.findHeaviestLeaf();
            currentRule.deleteUnnecesaryBranches();

            //System.out.println("Rule");
            //System.out.println(currentRule);

            // Remove instances from growing data
            newGrowData = new Instances(oldGrowData, oldGrowData.numInstances());
            Enumeration<Instance> enu = oldGrowData.enumerateInstances();
            while (enu.hasMoreElements()) {
                Instance instance = enu.nextElement();
                currentWeight = currentRule.weight(instance);
                if (Utils.sm(currentWeight, 1)) {
                    instance.setWeight(instance.weight() * (1 - currentWeight));
                    newGrowData.add(instance);
                }
            }
            newGrowData.compactify();
            oldGrowData = newGrowData;
            theRules.addElement(currentRule);
        }
    }

    /**
     * Outputs the classifier into a string.
     */
    @Override
    public String toString() {

        StringBuffer text = new StringBuffer();

        for (int i = 0; i < theRules.size(); i++) {
            text.append(theRules.elementAt(i) + "\n");
        }
        text.append("Number of Rules  : \t" + theRules.size() + "\n");
    	text.append("=> Number of inner nodes : \t" + numConditions(false) + "\n");
        text.append("\nAverage length of branches : \t" + 
        		Utils.roundDouble(averageBranchesLength(false),2) + "\n");
        text.append("\nAverage length of Branches weighted by leaves size : \t" + 
        		Utils.roundDouble(averageBranchesLength(true),2) + "\n");

        return text.toString();
    }

    /**
     * Classifies an instance.
     *
     * @exception Exception if instance can't be classified
     */
    public double classifyInstance(Instance instance) throws Exception {

        double maxProb = -1;
        double[] sumProbs;
        int maxIndex = 0;

        sumProbs = distributionForInstance(instance);
        for (int j = 0; j < sumProbs.length; j++) {
            if (Utils.gr(sumProbs[j], maxProb)) {
                maxIndex = j;
                maxProb = sumProbs[j];
            }
        }

        return maxIndex;
    }

    /**
     * Returns the class distribution for an instance.
     *
     * @exception Exception if distribution can't be computed
     */
    public double[] distributionForInstance(Instance instance) throws Exception {

        double[] currentProbs = null;
        double[] sumProbs;
        double currentWeight, weight = 1;
        int i, j;

        // Get probabilities.
        sumProbs = new double[instance.numClasses()];
        i = 0;
        while (Utils.gr(weight, 0)) {
            currentWeight = theRules.elementAt(i).weight(instance);
            if (Utils.gr(currentWeight, 0)) {
                currentProbs = theRules.elementAt(i).distributionForInstance(instance,false);
                for (j = 0; j < sumProbs.length; j++) {
                    sumProbs[j] += weight * currentProbs[j];
                }
                weight = weight * (1 - currentWeight);
            }
            i++;
        }


        return sumProbs;
    }

    /**
     * Outputs the number of rules in the classifier.
     */
    public int numRules() {

        return theRules.size();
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
     * Outputs the number of conditions among all the rules in the classifier.
     * If weighted is true, takes into account the proportion of instances fallen into each leaf
     */
    public double numConditions(boolean weighted) {

        double sum = (double)0.0;
        double rootSize = theRules.elementAt(0).localModel().distribution().total();
        for (int i = 0; i < theRules.size(); i++)
            sum += theRules.elementAt(i).numConditions(weighted, rootSize);
        return sum;
    }

    /**
     * Returns the average length of all the branches (rules) from root to leaf.
     * If weighted is true, takes into account the proportion of instances fallen into each leaf
     *
     * @return the average length of all the branches
     */
    public double averageBranchesLength(boolean weighted) {

        if (weighted)
            return numConditions(weighted);
        else
            return numConditions(weighted) / numRules();
    }
}
