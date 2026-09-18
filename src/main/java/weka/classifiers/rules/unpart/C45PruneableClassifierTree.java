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
 *    C45PruneableClassifierTree.java
 *    Copyright (C) 1999-2012 University of Waikato, Hamilton, New Zealand
 *
 */

package weka.classifiers.rules.unpart;

import java.util.Arrays;

import weka.classifiers.trees.j48.*;
import weka.core.*;
import weka.core.Capabilities.Capability;

/**
 * Class for handling a tree structure that can
 * be pruned using C4.5 procedures. It's a variation of the C45PruneableClassifierTree use by J48.
 * The getProbs method of ClassifierTree has been overriden to reflect how a ruleset should classify new examples.
 * as opossed to how a single decision tree does.
 *
 * Extra methods have been appeneded at the end of the class to implement PART's deicision tree treating procedures.
 *
 * @author Igor Ibarguren (igor.ibarguren@ehu.eus)
 * @version $Revision: 2 $
 */

public class C45PruneableClassifierTree
        extends ClassifierTree {

    /** for serialization */
    static final long serialVersionUID = -4813820170260388194L;

    /** True if the tree is to be pruned. */
    protected boolean m_pruneTheTree = false;

    /** True if the tree is to be collapsed. */
    protected boolean m_collapseTheTree = false;

    /** The confidence factor for pruning. */
    protected float m_CF = 0.25f;

    /** Is subtree raising to be performed? */
    protected boolean m_subtreeRaising = true;

    /** Cleanup after the tree has been built. */
    protected boolean m_cleanup = true;

    /**
     * Constructor for pruneable tree structure. Stores reference
     * to associated training data at each node.
     *
     * @param toSelectLocModel selection method for local splitting model
     * @param pruneTree true if the tree is to be pruned
     * @param cf the confidence factor for pruning
     * @param raiseTree
     * @param cleanup
     * @throws Exception if something goes wrong
     */
    public C45PruneableClassifierTree(ModelSelection toSelectLocModel,
                                      boolean pruneTree,float cf,
                                      boolean raiseTree,
                                      boolean cleanup,
                                      boolean collapseTree,
                                      int minNumObj)
            throws Exception {

        super(toSelectLocModel,minNumObj);

        m_pruneTheTree = pruneTree;
        m_CF = cf;
        m_subtreeRaising = raiseTree;
        m_cleanup = cleanup;
        m_collapseTheTree = collapseTree;
    }

    /**
     * Returns default capabilities of the classifier tree.
     *
     * @return      the capabilities of this classifier tree
     */
    public Capabilities getCapabilities() {
        Capabilities result = super.getCapabilities();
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
     * Method for building a pruneable classifier tree.
     *
     * @param data the data for building the tree
     * @throws Exception if something goes wrong
     */
    public void buildClassifier(Instances data) throws Exception {
        // can classifier tree handle the data?
//        getCapabilities().testWithFail(data);

        // remove instances with missing class
        data = new Instances(data);
        data.deleteWithMissingClass();

        buildTree(data, m_subtreeRaising || !m_cleanup);
        if (m_collapseTheTree) {
            collapse();
        }


        if (m_pruneTheTree) {
            prune();
        }
        if (m_cleanup) {
            cleanup(new Instances(data, 0));
        }
    }

    /**
     * Collapses a tree to a node if training error doesn't increase.
     */
    public final void collapse(){

        double errorsOfSubtree;
        double errorsOfTree;
        int i;

        if (!m_isLeaf){
            errorsOfSubtree = getTrainingErrors();
            errorsOfTree = localModel().distribution().numIncorrect();
            if (errorsOfSubtree >= errorsOfTree-1E-3){

                // Free adjacent trees
                m_sons = null;
                m_isLeaf = true;

                // Get NoSplit Model for tree.
                m_localModel = new NoSplit(localModel().distribution());
            }else
                for (i=0;i<m_sons.length;i++)
                    son(i).collapse();
        }
    }

    /**
     * Prunes a tree using C4.5's pruning procedure.
     *
     * @throws Exception if something goes wrong
     */
    public void prune() throws Exception {

        double errorsLargestBranch;
        double errorsLeaf;
        double errorsTree;
        int indexOfLargestBranch;
        C45PruneableClassifierTree largestBranch;
        int i;

        if (!m_isLeaf){

            // Prune all subtrees.
            for (i=0;i<m_sons.length;i++)
                son(i).prune();

            // Compute error for largest branch
            indexOfLargestBranch = localModel().distribution().maxBag();
            if (m_subtreeRaising) {
                errorsLargestBranch = son(indexOfLargestBranch).
                        getEstimatedErrorsForBranch((Instances)m_train);
            } else {
                errorsLargestBranch = Double.MAX_VALUE;
            }

            // Compute error if this Tree would be leaf
            errorsLeaf =
                    getEstimatedErrorsForDistribution(localModel().distribution());

            // Compute error for the whole subtree
            errorsTree = getEstimatedErrors();

            // Decide if leaf is best choice.
            if (Utils.smOrEq(errorsLeaf,errorsTree+0.1) &&
                    Utils.smOrEq(errorsLeaf,errorsLargestBranch+0.1)){

                // Free son Trees
                m_sons = null;
                m_isLeaf = true;

                // Get NoSplit Model for node.
                m_localModel = new NoSplit(localModel().distribution());
                //System.out.println("Leaf distribution total: "+localModel().distribution().total());
                return;
            }

            // Decide if largest branch is better choice
            // than whole subtree.
            if (Utils.smOrEq(errorsLargestBranch,errorsTree+0.1)){
                largestBranch = son(indexOfLargestBranch);
                m_sons = largestBranch.m_sons;
                m_localModel = largestBranch.localModel();
                m_isLeaf = largestBranch.m_isLeaf;
                //System.out.println("Raisiing: "+m_train.size());
                newDistribution(m_train);
                prune();
            }
        }
    }

    /**
     * Returns a newly created tree.
     *
     * @param data the data to work with
     * @return the new tree
     * @throws Exception if something goes wrong
     */
    protected ClassifierTree getNewTree(Instances data) throws Exception {

        C45PruneableClassifierTree newTree =
                new C45PruneableClassifierTree(m_toSelectModel, m_pruneTheTree, m_CF,
                        m_subtreeRaising, m_cleanup, m_collapseTheTree,m_minNumObj);
        //System.out.println("getNewTree");
        newTree.buildTree(data,m_subtreeRaising || !m_cleanup);

        return newTree;
    }

    /**
     * Computes estimated errors for tree.
     *
     * @return the estimated errors
     */
    private double getEstimatedErrors(){

        double errors = 0;
        int i;

        if (m_isLeaf)
            return getEstimatedErrorsForDistribution(localModel().distribution());
        else{
            for (i=0;i<m_sons.length;i++)
                errors = errors+son(i).getEstimatedErrors();
            return errors;
        }
    }

    /**
     * Computes estimated errors for one branch.
     *
     * @param data the data to work with
     * @return the estimated errors
     * @throws Exception if something goes wrong
     */
    private double getEstimatedErrorsForBranch(Instances data)
            throws Exception {

        Instances [] localInstances;
        double errors = 0;
        int i;

        if (m_isLeaf)
            return getEstimatedErrorsForDistribution(new Distribution(data));
        else{
            Distribution savedDist = localModel().distribution();
            
            localModel().resetDistribution(data);
            localInstances = (Instances[])localModel().split(data);
            localModel().resetDistribution(m_train);
           
            for (i=0;i<m_sons.length;i++)
                errors = errors+
                        son(i).getEstimatedErrorsForBranch(localInstances[i]);
            return errors;
        }
    }

    /**
     * Computes estimated errors for leaf.
     *
     * @param theDistribution the distribution to use
     * @return the estimated errors
     */
    private double getEstimatedErrorsForDistribution(Distribution
                                                             theDistribution){

        if (Utils.eq(theDistribution.total(),0))
            return 0;
        else
            return theDistribution.numIncorrect()+
                    Stats.addErrs(theDistribution.total(),
                            theDistribution.numIncorrect(),m_CF);
    }

    /**
     * Computes errors of tree on training data.
     *
     * @return the training errors
     */
    private double getTrainingErrors(){

        double errors = 0;
        int i;

        if (m_isLeaf)
            return localModel().distribution().numIncorrect();
        else{
            for (i=0;i<m_sons.length;i++)
                errors = errors+son(i).getTrainingErrors();
            return errors;
        }
    }

    /**
     * Method just exists to make program easier to read.
     *
     * @return the local split model
     */
    protected ClassifierSplitModel localModel(){

        return (ClassifierSplitModel)m_localModel;
    }

    /**
     * Computes new distributions of instances for nodes
     * in tree.
     *
     * @param data the data to compute the distributions for
     * @throws Exception if something goes wrong
     */
    private void newDistribution(Instances data) throws Exception {

        Instances [] localInstances;
        //System.out.println("Data: "+data.size());
        localModel().resetDistribution(data);
        m_train = data;
        if (!m_isLeaf){
            localInstances =
                    (Instances [])localModel().split(data);
            for (int i = 0; i < m_sons.length; i++)
                son(i).newDistribution(localInstances[i]);
        } else {
            //System.out.println("New leaf distribution total: "+localModel().distribution().total());

            // Check whether there are some instances at the leaf now!
            if (!Utils.eq(data.sumOfWeights(), 0)) {
                m_isEmpty = false;
            }
        }
    }

    /**
     * Method just exists to make program easier to read.
     */
    private C45PruneableClassifierTree son(int index){

        return (C45PruneableClassifierTree)m_sons[index];
    }

    /**
     * Returns the revision string.
     *
     * @return		the revision
     */
    public String getRevision() {
        return RevisionUtils.extract("$Revision: 11006 $");
    }



    @Override
    public String toString() {

        try {
            StringBuffer text;

            text = new StringBuffer();
            if (m_isLeaf) {
                text.append(": ");
                text.append(m_localModel.dumpLabel(0, m_train) + "\n");
            } else {
                dumpDecList(text);
                // dumpTree(0,text);
            }
            return text.toString();
        } catch (Exception e) {
            return "Can't print rule.";
        }
    }

    public String dumpTree() {

        return super.toString();
    }


    @Override
    protected double getProbs(int classIndex, Instance instance, double weight) throws Exception {
        if(this.m_isLeaf) {
            return weight * this.localModel().classProb(classIndex, instance, -1);
        } else {
            int treeIndex = this.localModel().whichSubset(instance);
            if(treeIndex == -1) {
                double[] weights = this.localModel().weights(instance);
                return son(indeX).getProbs(classIndex, instance, weights[this.indeX] * weight);
            } else {
                return treeIndex == this.indeX?this.son(this.indeX).getProbs(classIndex, instance, weight):0.0D;
            }
        }
    }

    protected int indeX;

    /**
     * Method to print the rule in String format.
     */
    protected void dumpDecList(StringBuffer text) throws Exception {

        text.append(m_localModel.leftSide(m_train));
        text.append(m_localModel.rightSide(indeX, m_train));
        if (m_sons[indeX].m_isLeaf) {
            text.append(": ");
            text.append(m_localModel.dumpLabel(indeX, m_train) + "\n");
        } else {
            text.append(" AND\n");
            son(indeX).dumpDecList(text);
        }
    }

    /**
     * Iterative method to set the indeX on all nodes.
     */
    public void findHeaviestLeaf(){
        indeX = chooseLastIndex();
        if(!m_isLeaf){
            son(indeX).findHeaviestLeaf();
        }
    }
    /**
     * Selects the branch leading to the node with the greatest number of examples.
     */
    public int chooseLastIndex() {

        int minIndex = 0;
        double estimated, min = Double.MAX_VALUE;

        if (!m_isLeaf) {
            for (int i = 0; i < m_sons.length; i++) {
                if (Utils.grOrEq(localModel().distribution().perBag(i), m_minNumObj)) {
                    estimated = son(i).getSizeOfBranch();
                    if (Utils.sm(estimated, min)) {
                        min = estimated;
                        minIndex = i;
                    }
                }
            }
        }

        return minIndex;
    }

    /**
     * Method to delete any tree node branch NOT leading to the node with greatest weight.
     */
    public void deleteUnnecesaryBranches(){

        if(!m_isLeaf){
            for(int i=0;i< m_sons.length;i++){
                son(i).deleteUnnecesaryBranches();
                if(i != indeX){
                    m_sons[i] = null;
                }
            }
        }
    }


    /**
     * Returns the number of instances covered by a branch
     */
    protected double getSizeOfBranch() {
        if (m_isLeaf) {
            return -localModel().distribution().total();
        } else {

            double min = Double.MAX_VALUE;
            for(int i=0;i<m_sons.length;i++){

                double sizeOfThisBranch = son(i).getSizeOfBranch();
                if(Utils.gr(min,sizeOfThisBranch)){
                    min = sizeOfThisBranch;
                }
            }
            return min;
        }
    }



    /**
     * Returns the weight a rule assigns to an instance.
     *
     * @exception Exception if something goes wrong
     */
    public double weight(Instance instance) throws Exception {

        int subset;

        if (m_isLeaf) {
            return 1;
        }
        subset = m_localModel.whichSubset(instance);
        if (subset == -1) {
            return (m_localModel.weights(instance))[indeX]
                    * son(indeX).weight(instance);
        }
        if (subset == indeX) {
            return son(indeX).weight(instance);
        }
        return 0;
    }

    /**
     * Outputs the number of conditions of the rule.
     * If weighted is true, takes into account the proportion of instances fallen into each leaf
     */
    public double numConditions(boolean weighted, double rootSize) {
        return countConditions(weighted, 0, rootSize);
    }

    /**
     * Counts the number of conditions of the rule.
     * If weighted is true, takes into account the proportion of instances fallen into each leaf
     */
    public double countConditions(boolean weighted, int partialCount, double rootSize) {
        if (m_isLeaf) {
            if (weighted) {
                double leafSize = m_localModel.distribution().total();
                return ((leafSize / rootSize) * partialCount);
            } else
                return partialCount;
        }
        else
            return son(indeX).countConditions(weighted, partialCount + 1, rootSize);
    }
}